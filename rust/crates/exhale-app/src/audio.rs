//! Real-time stereo "Harmonica Draw/Blow Chords" synthesizer backed by `cpal`
//! (Windows WASAPI shared mode, macOS CoreAudio, Linux ALSA/PulseAudio).
//!
//! Exact 1:1 DSP twin of Android `BreathingAudioSynth.kt`:
//! - **Inhale ("draw"):** Warm lifted reed chord (`G3, B3, D4, E4`) swelling
//!   smoothly with breath pressure as a warm low-pass filter opens and a whisper
//!   of filtered breath air rises — zero pitch bending (no siren/revving feel).
//! - **Exhale ("blow"):** Resolves down to a grounded tonic home chord
//!   (`C3, G3, C4, E4`), tapering softly toward calm stillness as the filter closes.
//! - **Holds:** Softly sustains the current chord at a quiet resonant hum.
//! - Lock-free atomic state + 45-100 ms internal smoothing for zero clicks on
//!   global Mute/Unmute hotkeys.

use std::{
    f64::consts::PI,
    sync::{
        atomic::{AtomicBool, AtomicU32, AtomicU8, Ordering},
        Arc,
    },
};

use anyhow::{Context, Result};
use cpal::{
    traits::{DeviceTrait, HostTrait, StreamTrait},
    SampleFormat, Stream, StreamConfig,
};
use exhale_core::{controller::BreathingState, types::BreathingPhase};
use log::{info, warn};

const INHALE_FREQS: [f64; 4] = [196.00, 246.94, 293.66, 329.63]; // G3, B3, D4, E4
const INHALE_WEIGHTS: [f64; 4] = [0.42, 0.26, 0.22, 0.14];

const EXHALE_FREQS: [f64; 4] = [130.81, 196.00, 261.63, 329.63]; // C3, G3, C4, E4
const EXHALE_WEIGHTS: [f64; 4] = [0.26, 0.34, 0.28, 0.14];

const TREMOLO_HZ: f64 = 3.8;
const MASTER_HEADROOM: f64 = 0.88;
const TWO_PI: f64 = 2.0 * PI;

/// Lock-free atomic state written by the controller / UI thread and read on
/// every real-time audio callback without blocking.
pub struct AudioSharedState {
    hold_time_bits: AtomicU32,
    phase:          AtomicU8,
    active:         AtomicBool,
    volume_bits:    AtomicU32,
}

impl AudioSharedState {
    pub fn new() -> Self {
        Self {
            hold_time_bits: AtomicU32::new(0.0f32.to_bits()),
            phase:          AtomicU8::new(0),
            active:         AtomicBool::new(false),
            volume_bits:    AtomicU32::new(0.35f32.to_bits()),
        }
    }

    pub fn update(&self, state: Option<BreathingState>, is_playing: bool, volume: f64) {
        if let Some(s) = state {
            self.hold_time_bits.store(s.hold_time.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
            self.phase.store(s.phase.shader_value() as u8, Ordering::Relaxed);
        }
        self.volume_bits.store((volume as f32).clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
        self.active.store(is_playing && volume > 0.001, Ordering::Relaxed);
    }
}

struct HarmonicaChordSynth {
    sr:                f64,
    two_pi_over_sr:    f64,
    inhale_phases:     [f64; 4],
    exhale_phases:     [f64; 4],
    tremolo_phase:     f64,

    smooth_in_env:     f64,
    smooth_ex_env:     f64,
    smooth_brightness: f64,
    smooth_cutoff_hz:  f64,
    smooth_mute_gain:  f64,
    smooth_volume:     f64,

    env_alpha:         f64,
    filter_ctrl_alpha: f64,
    mute_alpha:        f64,
    vol_alpha:         f64,

    lp_l:              f64,
    lp_r:              f64,

    rng_state:         u64,
    prev_noise:        f64,
    air_hp:            f64,
    air_lp1:           f64,
    air_lp2:           f64,

    d1:                Vec<f64>,
    d2:                Vec<f64>,
    i1:                usize,
    i2:                usize,
}

impl HarmonicaChordSynth {
    fn new(sample_rate: u32) -> Self {
        let sr = sample_rate.max(8_000) as f64;
        let d1_len = ((sr * 0.037) as usize).max(16);
        let d2_len = ((sr * 0.053) as usize).max(16);
        Self {
            sr,
            two_pi_over_sr:    TWO_PI / sr,
            inhale_phases:     [0.0; 4],
            exhale_phases:     [0.0; 4],
            tremolo_phase:     0.0,
            smooth_in_env:     0.0,
            smooth_ex_env:     0.0,
            smooth_brightness: 0.35,
            smooth_cutoff_hz:  600.0,
            smooth_mute_gain:  0.0,
            smooth_volume:     0.35,
            env_alpha:         one_pole_alpha(0.045, sr),
            filter_ctrl_alpha: one_pole_alpha(0.050, sr),
            mute_alpha:        one_pole_alpha(0.035, sr),
            vol_alpha:         one_pole_alpha(0.030, sr),
            lp_l:              0.0,
            lp_r:              0.0,
            rng_state:         0x5EED_CAFE_BABE_1234,
            prev_noise:        0.0,
            air_hp:            0.0,
            air_lp1:           0.0,
            air_lp2:           0.0,
            d1:                vec![0.0; d1_len],
            d2:                vec![0.0; d2_len],
            i1:                0,
            i2:                0,
        }
    }

    #[inline]
    fn next_noise(&mut self) -> f64 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        ((x >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))) * 2.0 - 1.0
    }

    #[inline]
    fn next_stereo_frame(
        &mut self,
        t_in_env: f64,
        t_ex_env: f64,
        t_bright: f64,
        t_cutoff: f64,
        t_mute:   f64,
        t_vol:    f64,
    ) -> (f32, f32) {
        self.smooth_in_env     += (t_in_env - self.smooth_in_env)     * self.env_alpha;
        self.smooth_ex_env     += (t_ex_env - self.smooth_ex_env)     * self.env_alpha;
        self.smooth_brightness += (t_bright - self.smooth_brightness) * self.filter_ctrl_alpha;
        self.smooth_cutoff_hz  += (t_cutoff - self.smooth_cutoff_hz)  * self.filter_ctrl_alpha;
        self.smooth_mute_gain  += (t_mute   - self.smooth_mute_gain)  * self.mute_alpha;
        self.smooth_volume     += (t_vol    - self.smooth_volume)     * self.vol_alpha;

        self.tremolo_phase = wrap_phase(self.tremolo_phase + TREMOLO_HZ * self.two_pi_over_sr);
        let trem = 1.0 + 0.025 * self.tremolo_phase.sin();

        let mut sig_l = 0.0;
        let mut sig_r = 0.0;

        if self.smooth_in_env > 1e-5 {
            for k in 0..4 {
                self.inhale_phases[k] = wrap_phase(self.inhale_phases[k] + INHALE_FREQS[k] * self.two_pi_over_sr);
                let v = reed_sample(self.inhale_phases[k], self.smooth_brightness)
                    * INHALE_WEIGHTS[k]
                    * self.smooth_in_env;
                let pan = 0.42 + 0.16 * (k as f64 / 3.0);
                sig_l += v * (1.0 - pan) * 1.4;
                sig_r += v * pan * 1.4;
            }
        }

        if self.smooth_ex_env > 1e-5 {
            for k in 0..4 {
                self.exhale_phases[k] = wrap_phase(self.exhale_phases[k] + EXHALE_FREQS[k] * self.two_pi_over_sr);
                let v = reed_sample(self.exhale_phases[k], self.smooth_brightness)
                    * EXHALE_WEIGHTS[k]
                    * self.smooth_ex_env;
                let pan = 0.42 + 0.16 * (k as f64 / 3.0);
                sig_l += v * (1.0 - pan) * 1.4;
                sig_r += v * pan * 1.4;
            }
        }

        // Whisper of soft band-passed breath air
        let white = self.next_noise();
        self.air_hp = 0.96 * (self.air_hp + white - self.prev_noise);
        self.prev_noise = white;
        self.air_lp1 += (self.air_hp - self.air_lp1) * 0.08;
        self.air_lp2 += (self.air_lp1 - self.air_lp2) * 0.08;
        let air = self.air_lp2 * (self.smooth_in_env + self.smooth_ex_env) * 0.055;

        let lp_alpha = lowpass_alpha(self.smooth_cutoff_hz, self.sr);
        self.lp_l += ((sig_l + air) * trem - self.lp_l) * lp_alpha;
        self.lp_r += ((sig_r + air) * trem - self.lp_r) * lp_alpha;

        // Gentle stereo room tail
        let wet_l = self.d1[self.i1];
        let wet_r = self.d2[self.i2];
        self.d1[self.i1] = self.lp_l + wet_r * 0.38;
        self.d2[self.i2] = self.lp_r + wet_l * 0.38;
        self.i1 += 1;
        if self.i1 >= self.d1.len() { self.i1 = 0; }
        self.i2 += 1;
        if self.i2 >= self.d2.len() { self.i2 = 0; }

        let gain  = self.smooth_mute_gain * self.smooth_volume * MASTER_HEADROOM;
        let out_l = ((self.lp_l * 0.80 + wet_l * 0.20) * gain).tanh() as f32;
        let out_r = ((self.lp_r * 0.80 + wet_r * 0.20) * gain).tanh() as f32;
        (out_l, out_r)
    }

    fn render_buffer<T: cpal::Sample + cpal::FromSample<f32>>(
        &mut self,
        data:     &mut [T],
        channels: usize,
        shared:   &AudioSharedState,
    ) {
        let t_hold = f32::from_bits(shared.hold_time_bits.load(Ordering::Relaxed)) as f64;
        let phase_u8 = shared.phase.load(Ordering::Relaxed);
        let t_mute = if shared.active.load(Ordering::Relaxed) { 1.0 } else { 0.0 };
        let t_vol  = f32::from_bits(shared.volume_bits.load(Ordering::Relaxed)) as f64;

        let (t_in_env, t_ex_env, t_bright, t_cutoff) = if phase_u8 == BreathingPhase::Inhale.shader_value() as u8 {
            let arch = (PI * t_hold).sin().clamp(0.0, 1.0).powf(0.85);
            (arch * (0.45 + 0.55 * t_hold), 0.0, 0.25 + 0.75 * t_hold, 420.0 + 950.0 * t_hold.powf(0.8))
        } else if phase_u8 == BreathingPhase::HoldAfterInhale.shader_value() as u8 {
            (0.28, 0.0, 0.45, 620.0)
        } else if phase_u8 == BreathingPhase::Exhale.shader_value() as u8 {
            let arch = (PI * t_hold).sin().clamp(0.0, 1.0).powf(0.85);
            (0.0, arch * (1.0 - 0.55 * t_hold), 0.80 * (1.0 - t_hold) + 0.15, 1150.0 * (1.0 - 0.70 * t_hold) + 280.0)
        } else {
            (0.0, 0.22, 0.20, 420.0)
        };

        if t_mute == 0.0 && self.smooth_mute_gain < 1e-5 {
            self.smooth_mute_gain = 0.0;
            for sample in data.iter_mut() {
                *sample = T::from_sample(0.0f32);
            }
            return;
        }

        let ch = channels.max(1);
        for frame in data.chunks_mut(ch) {
            let (l, r) = self.next_stereo_frame(t_in_env, t_ex_env, t_bright, t_cutoff, t_mute, t_vol);
            if ch == 1 {
                frame[0] = T::from_sample((l + r) * 0.5);
            } else {
                frame[0] = T::from_sample(l);
                frame[1] = T::from_sample(r);
                for extra in &mut frame[2..] {
                    *extra = T::from_sample(0.0f32);
                }
            }
        }
    }
}

/// Owns the live `cpal::Stream` and shared lock-free state handle.
pub struct AudioEngine {
    pub shared: Arc<AudioSharedState>,
    _stream:    Stream,
}

impl AudioEngine {
    pub fn start() -> Result<Self> {
        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .context("no default audio output device")?;
        let supported = device
            .default_output_config()
            .context("query default audio output config")?;
        let sample_format = supported.sample_format();
        let config: StreamConfig = supported.into();
        let sample_rate = config.sample_rate.0;
        let channels = config.channels as usize;

        let shared = Arc::new(AudioSharedState::new());
        let shared_cb = Arc::clone(&shared);
        let mut synth = HarmonicaChordSynth::new(sample_rate);
        let err_fn = |err| warn!("audio stream error: {err}");

        let stream = match sample_format {
            SampleFormat::F32 => device.build_output_stream(
                &config,
                move |data: &mut [f32], _| synth.render_buffer(data, channels, &shared_cb),
                err_fn,
                None,
            )?,
            SampleFormat::I16 => device.build_output_stream(
                &config,
                move |data: &mut [i16], _| synth.render_buffer(data, channels, &shared_cb),
                err_fn,
                None,
            )?,
            SampleFormat::U16 => device.build_output_stream(
                &config,
                move |data: &mut [u16], _| synth.render_buffer(data, channels, &shared_cb),
                err_fn,
                None,
            )?,
            other => anyhow::bail!("unsupported audio sample format: {other:?}"),
        };

        stream.play().context("start audio output stream")?;
        info!("audio engine started ({sample_rate} Hz, {channels} ch, {sample_format:?})");
        Ok(Self { shared, _stream: stream })
    }
}

#[inline]
fn reed_sample(phase: f64, brightness: f64) -> f64 {
    let b = brightness.clamp(0.0, 1.0);
    phase.sin() * 0.62
        + (2.0 * phase).sin() * (0.14 + 0.22 * b)
        + (3.0 * phase).sin() * (0.06 + 0.16 * b)
        + (4.0 * phase).sin() * (0.015 + 0.06 * b)
        + (5.0 * phase).sin() * (0.008 + 0.035 * b)
}

#[inline]
fn one_pole_alpha(time_constant_secs: f64, sample_rate: f64) -> f64 {
    1.0 - (-1.0 / (time_constant_secs * sample_rate)).exp()
}

#[inline]
fn lowpass_alpha(cutoff_hz: f64, sample_rate: f64) -> f64 {
    let rc = 1.0 / (TWO_PI * cutoff_hz.max(80.0));
    let dt = 1.0 / sample_rate;
    dt / (rc + dt)
}

#[inline]
fn wrap_phase(phase: f64) -> f64 {
    if phase >= TWO_PI { phase - TWO_PI } else { phase }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synth_renders_bounded_stereo_across_all_phases_and_fades_on_mute() {
        let shared = AudioSharedState::new();
        let mut synth = HarmonicaChordSynth::new(48_000);
        let mut buf = vec![0.0f32; 1024 * 2];

        for phase in [
            BreathingPhase::Inhale,
            BreathingPhase::HoldAfterInhale,
            BreathingPhase::Exhale,
            BreathingPhase::HoldAfterExhale,
        ] {
            let snap = BreathingState { phase, progress: 0.5, hold_time: 0.5 };
            shared.update(Some(snap), true, 0.7);
            for _ in 0..8 {
                synth.render_buffer(&mut buf, 2, &shared);
            }
            let peak = buf.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
            assert!(buf.iter().all(|s| s.is_finite()), "non-finite sample in {phase:?}");
            assert!(peak > 0.02 && peak <= 1.0, "unexpected peak {peak} in {phase:?}");
        }

        // Mute and allow ~500 ms smooth fade out
        shared.update(None, false, 0.7);
        for _ in 0..25 {
            synth.render_buffer(&mut buf, 2, &shared);
        }
        let tail_peak = buf.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
        assert!(tail_peak < 0.002, "expected silent tail after mute, got {tail_peak}");
    }
}
