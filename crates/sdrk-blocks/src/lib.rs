#![doc = include_str!("../README.md")]
#![no_std]
#![forbid(unsafe_code)]
#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::todo,
    clippy::unimplemented,
    clippy::indexing_slicing
)]

mod block;
mod blocks;
mod chain;
pub mod describe;
pub mod design;
mod drift;
mod error;
mod fork;
mod lock_watch;
mod param_map;
mod ports;
mod sample;
mod storage;

pub use block::{Block, BlockTiming, FrameMeta, ParamValue};
pub use blocks::add::{AddBlock, AddRealBlock};
pub use blocks::additive_descramble::{AdditiveDescrambleBlock, AdditiveDescrambleRealBlock};
pub use blocks::additive_scramble::{
    AdditiveScrambleBlock, AdditiveScrambleConfig, AdditiveScrambleRealBlock,
};
pub use blocks::adsb_decode::{
    ADSB_ADDRESS_PARITY, ADSB_CHUNK, ADSB_ICAO_CAPACITY, ADSB_ICAO_SLOTS, ADSB_ICAO_TTL,
    AdsbDecodeBlock, AdsbDecodeConfig,
};
pub use blocks::adsb_parse::{ADSB_PARSE_AIRCRAFT, AdsbParseBlock, AdsbParseConfig};
pub use blocks::afc::{AFC_PIECE, AfcBlock, AfcConfig};
pub use blocks::agc::{AgcBlock, AgcConfig};
pub use blocks::am_demod::{AM_DEMOD_CHUNK, AmDemodBlock, AmDemodConfig};
pub use blocks::am_mod::{AmModBlock, AmModConfig};
pub use blocks::auto_notch::{AutoNotchConfig, AutoNotchRealBlock};
pub use blocks::band_pulse_detect::{
    BAND_PULSE_CHUNK, BAND_PULSE_LEAD, BAND_PULSE_MAX_LANES, BAND_PULSE_MIN_RATE_HZ,
    BAND_PULSE_WARMUP, BandPulseDetectBlock, BandPulseDetectConfig, PulseModulation,
};
pub use blocks::biquad::{BiquadBlock, BiquadConfig, BiquadElem, BiquadRealBlock};
pub use blocks::bit_deinterleave::BitDeinterleaveBlock;
pub use blocks::bit_descramble::BitDescrambleBlock;
pub use blocks::bit_interleave::{
    BitInterleaveBlock, BitInterleaveConfig, DelayRule, InterleaveRule, InterleaveStore,
};
pub use blocks::bit_scramble::{BitPolynomial, BitScrambleBlock, BitScrambleConfig, Scrambler};
pub use blocks::burst_detect::{
    BURST_DETECT_CHUNK, BURST_DETECT_MAX_PULSES, BURST_DETECT_MAX_WINDOW, BURST_DETECT_SEGMENTS,
    BurstDetectBlock, BurstDetectConfig, BurstDetectOutput, BurstFigures, NoiseFigures,
};
pub use blocks::carrier_estimate::{
    CARRIER_ESTIMATE_MAX_AVERAGES, CARRIER_ESTIMATE_MAX_FFT, CARRIER_ESTIMATE_MIN_FFT,
    CarrierEstimateBlock, CarrierEstimateConfig, CarrierFigures,
};
pub use blocks::channel_select::{ChannelSelectBlock, ChannelSelectConfig};
pub use blocks::channelize::{ChannelizeBlock, ChannelizeConfig};
pub use blocks::constellation_stats::{
    CONSTELLATION_STATS_MAX_CLUSTERS, CONSTELLATION_STATS_MAX_LANES,
    CONSTELLATION_STATS_MAX_WINDOW, CONSTELLATION_STATS_MIN_WINDOW, ClusterFigures,
    ConstellationFigures, ConstellationStatsBlock, ConstellationStatsConfig,
    ConstellationStatsLanesBlock, GroupFigures, LaneFigures,
};
pub use blocks::convert::{ConvertBlock, ConvertConfig, ConvertRealBlock};
pub use blocks::convert_out::{ConvertOutBlock, ConvertOutConfig, ConvertOutRealBlock};
pub use blocks::correlate::{
    CORRELATE_MAX_SAMPLES_PER_CHIP, CorrelateBlock, CorrelateConfig, correlate_fft_size,
};
pub use blocks::costas::{CostasBlock, CostasConfig};
pub use blocks::cyclic_spectrum::{
    CYCLIC_SPECTRUM_MAX_AVERAGES, CYCLIC_SPECTRUM_MAX_CHANNELS, CYCLIC_SPECTRUM_MAX_CYCLE_FFT,
    CYCLIC_SPECTRUM_MAX_HOPS, CYCLIC_SPECTRUM_MAX_LAG, CYCLIC_SPECTRUM_MAX_LINES,
    CYCLIC_SPECTRUM_MIN_CHANNELS, CYCLIC_SPECTRUM_MIN_CYCLE_FFT, CYCLIC_SPECTRUM_MIN_HOPS,
    CYCLIC_SPECTRUM_MIN_LAG, CycleFigures, CyclesFigures, CyclicFigures, CyclicSpectrumBlock,
    CyclicSpectrumConfig, CyclicSpectrumLagBlock, CyclicSpectrumMethod, LagFigures, OfdmFigures,
};
pub use blocks::cumulants::{
    CUMULANTS_MAX_LANES, CUMULANTS_MAX_WINDOW, CUMULANTS_MIN_WINDOW, CumulantFigures,
    CumulantGroupFigures, CumulantLaneFigures, CumulantsBlock, CumulantsConfig,
    CumulantsLanesBlock, CumulantsNoise,
};
pub use blocks::dc_block::{DcBlockBlock, DcBlockConfig, DcBlockRealBlock};
pub use blocks::ddc::{DdcBlock, DdcConfig};
pub use blocks::decimate::{DecimateBlock, DecimateConfig, DecimateRealBlock};
pub use blocks::deemphasis::{DeemphasisBlock, DeemphasisConfig, DeemphasisRealBlock};
pub use blocks::delay::{DelayBlock, DelayConfig, DelayRealBlock};
pub use blocks::depuncture::DepunctureBlock;
pub use blocks::differential_demod::{
    DifferentialDemodBlock, DifferentialDemodConfig, DifferentialDemodLanesBlock,
};
pub use blocks::differential_mod::{
    DifferentialModBlock, DifferentialModConfig, DifferentialStart,
};
pub use blocks::duc::{DucBlock, DucConfig};
pub use blocks::emission_detect::{
    EMISSION_DETECT_MAX_EMISSIONS, EmissionDetectBlock, EmissionDetectConfig, EmissionFigures,
};
pub use blocks::equalize::{EqualizeBlock, EqualizeConfig};
pub use blocks::fft::{FftBlock, FftConfig, FftScaling};
pub use blocks::fir::{FirBlock, FirConfig};
pub use blocks::fm_demod::{FM_DEMOD_CHUNK, FmDemodBlock, FmDemodConfig};
pub use blocks::fm_mod::{FmModBlock, FmModConfig};
pub use blocks::fm_stereo_demod::{FM_STEREO_DEMOD_CHUNK, FmStereoDemodBlock, FmStereoDemodConfig};
pub use blocks::fm_stereo_mod::{FmStereoModBlock, FmStereoModConfig};
pub use blocks::fm_stereo_rds_mod::{FmStereoRdsModBlock, FmStereoRdsModConfig};
pub use blocks::frame_decode::{FrameDecodeBlock, FrameDecodeConfig, FrameRotations};
pub use blocks::frame_encode::{FrameEncodeBlock, FrameEncodeConfig, FrameIdle};
pub use blocks::from_lanes::{FromLanesBlock, FromLanesConfig};
pub use blocks::fsk_demod::{
    FSK_DEMOD_CHUNK, FskDemodBlock, FskDemodConfig, TED_GAIN_2FSK, TED_GAIN_4FSK,
};
pub use blocks::fsk_mod::{FSK_MOD_CHUNK, FskModBlock, FskModConfig};
pub use blocks::halfband_decimate::{
    HalfbandDecimateBlock, HalfbandDecimateConfig, HalfbandDecimateRealBlock,
};
pub use blocks::hdlc_decode::{HdlcDecodeBlock, HdlcDecodeConfig};
pub use blocks::hdlc_encode::{HdlcEncodeBlock, HdlcEncodeConfig};
pub use blocks::histogram::{
    HISTOGRAM_CHUNK, HISTOGRAM_MAX_BINS, HISTOGRAM_MAX_MODES, HISTOGRAM_MAX_WINDOW,
    HISTOGRAM_MIN_BINS, HISTOGRAM_MIN_WINDOW, HistogramConfig, HistogramFigures,
    HistogramModeFigures, HistogramRealBlock, HistogramSample,
};
pub use blocks::ifft::{IfftBlock, IfftConfig};
pub use blocks::imag_part::ImagPartBlock;
pub use blocks::interpolate::{InterpolateBlock, InterpolateConfig, InterpolateRealBlock};
pub use blocks::interval_stats::{
    INTERVAL_STATS_MAX_CLASSES, INTERVAL_STATS_MAX_PAIRS, IntervalClassFigures, IntervalCoding,
    IntervalFigures, IntervalSet, IntervalStatsBlock, IntervalStatsConfig,
};
pub use blocks::iq_offset::{IQ_OFFSET_MAX_SPS, IqOffsetBlock, IqOffsetConfig, IqPart};
pub use blocks::mag::{MagBlock, MagConfig};
pub use blocks::make_complex::MakeComplexBlock;
pub use blocks::modulation_estimate::{
    MODULATION_ESTIMATE_MAX_FFT, MODULATION_ESTIMATE_MAX_WINDOW, MODULATION_ESTIMATE_MIN_FFT,
    MODULATION_ESTIMATE_MIN_WINDOW, ModulationClass, ModulationEstimateBlock,
    ModulationEstimateConfig, ModulationFigures, SampleFeatures, SymbolFeatures,
};
pub use blocks::morse_decode::{MorseDecodeBlock, MorseDecodeConfig};
pub use blocks::morse_encode::{MorseEncodeBlock, MorseEncodeConfig};
pub use blocks::moving_sum::{MovingSumBlock, MovingSumConfig};
pub use blocks::mul::{MulBlock, MulRealBlock};
pub use blocks::nco::{NcoBlock, NcoConfig, NcoRealBlock};
pub use blocks::noise::{NoiseBlock, NoiseConfig, NoiseRealBlock};
pub use blocks::noise_blank::{NoiseBlankBlock, NoiseBlankConfig};
pub use blocks::noise_floor::{NoiseFloorBias, NoiseFloorBlock, NoiseFloorConfig};
pub use blocks::ofdm_demod::{OFDM_DEMOD_PARAMS, OfdmDemodBlock, OfdmDemodConfig, OfdmEqualize};
pub use blocks::ofdm_mod::{OFDM_MOD_PARAMS, OfdmModBlock, OfdmModConfig, OfdmModulation};
pub use blocks::ofdm_sync::{
    OFDM_SYNC_CHUNK, OFDM_SYNC_PACKET_BYTES, OfdmSyncBlock, OfdmSyncConfig, OfdmSyncFrame,
    OfdmSyncState,
};
pub use blocks::ook_demod::{
    OOK_DEMOD_CHUNK, OOK_LOW_RATIO, OOK_MIN_SWING, OOK_THRESHOLD, OokDemodBlock, OokDemodConfig,
    TED_GAIN_OOK,
};
pub use blocks::ook_mod::{OOK_MOD_CHUNK, OokModBlock, OokModConfig};
pub use blocks::preemph_limit::{PreemphLimitBlock, PreemphLimitConfig, PreemphLimitElem};
pub use blocks::psk_demod::{PSK_DEMOD_CHUNK, PskDemodBlock, PskDemodConfig};
pub use blocks::psk_mod::{PSK_MOD_CHUNK, PSK_MOD_PARAMS, PskModBlock, PskModConfig, PskVariant};
pub use blocks::pulse_key::{
    PULSE_KEY_OFF, PULSE_KEY_ON, PULSE_KEY_PAIRS, PULSE_KEY_QUEUE, PulseKeyBlock, PulseKeyConfig,
    PulseKeyMode,
};
pub use blocks::pulse_match::{PulseMatchBlock, PulseMatchConfig};
pub use blocks::pulse_shape::{PULSE_SHAPE_MAX_SPS, PulseShapeBlock, PulseShapeConfig};
pub use blocks::puncture::{PunctureBlock, PunctureConfig, PunctureMode, PunctureRule};
pub use blocks::qam_acquire::{
    AcquireWindow, QAM_ACQUISITION_SKIP, QAM_ACQUISITION_SYMBOLS, QamAcquireBlock, QamAcquireConfig,
};
pub use blocks::qam_demod::{
    QAM_ACQUISITION_CHECK, QAM_ACQUISITION_VERIFY_TOLERANCE, QAM_DEMOD_CHUNK, QAM_DEMOD_PARAMS,
    QAM_DENSE_SYNC_BW, QAM_HANDOVER_SYMBOLS, QAM_SYNC_BW, QAM_TRACKER_HOLD_BW, QAM_TRACKER_PULL_BW,
    QAM_WATCH_CHECKS, QAM_WATCH_GAP_WINDOWS, QAM_WATCH_STALL_CHECKS, QAM_WATCH_WEIGHT_ENERGY_4,
    QAM_WATCH_WEIGHT_ENERGY_16, QAM_WATCH_WEIGHT_ENERGY_64, QAM_WATCH_WEIGHT_ENERGY_256,
    QAM_WATCH_WEIGHT_ENERGY_1024, QAM256_ACQUISITION_CHECK, QAM1024_ACQUISITION_CHECK,
    QamDemodBlock, QamDemodConfig, QamDemodLock, qam_acquisition_check, qam_sync_bw,
    qam_watch_converged_bound, qam_watch_weight_floor,
};
pub use blocks::qam_frame_decode::{
    QAM_FRAME_DECODE_PARAMS, QAM_FRAME_TIMEOUT, QAM_FRAME_WATCH_LAG, QamFrameDecodeBlock,
    QamFrameDecodeConfig, qam_frame_timeout,
};
pub use blocks::qam_frame_encode::{
    QAM_FRAME_ENCODE_PARAMS, QamFrameEncodeBlock, QamFrameEncodeConfig,
};
pub use blocks::qam_mod::{QAM_MOD_CHUNK, QAM_MOD_PARAMS, QamModBlock, QamModConfig};
pub use blocks::quad_demod::{QuadDemodBlock, QuadDemodConfig};
pub use blocks::rds_decode::{RdsDecodeBlock, RdsDecodeConfig};
pub use blocks::rds_demod::{
    RDS_DEMOD_CHUNK, RDS_DEMOD_MIN_RATE_HZ, RdsDemodBlock, RdsDemodConfig,
};
pub use blocks::rds_encode::{
    RDS_PACKET_GROUP, RDS_PACKET_PS, RDS_PACKET_RT, RdsEncodeBlock, RdsEncodeConfig,
};
pub use blocks::real_part::RealPartBlock;
pub use blocks::real_to_iq::RealToIqBlock;
pub use blocks::resample::{
    RESAMPLE_TUNED_PHASES, ResampleBlock, ResampleConfig, ResampleRealBlock,
};
pub use blocks::rolloff_estimate::{
    ROLLOFF_ESTIMATE_MAX_AVERAGES, ROLLOFF_ESTIMATE_MAX_FFT, ROLLOFF_ESTIMATE_MIN_FFT,
    RolloffEstimateBlock, RolloffEstimateConfig, RolloffEstimatePulse, RolloffFigures,
};
pub use blocks::rotate::{RotateBlock, RotateConfig};
pub use blocks::scale::{ScaleBlock, ScaleConfig};
pub use blocks::scramble::{SCRAMBLE_CHUNK, ScrambleBlock, ScrambleConfig};
pub use blocks::sensor_decode::{
    SENSOR_ALL_DECODERS, SENSOR_CROSS_CHANNEL_S, SENSOR_SEEN, SENSOR_TRAIN_PAIRS,
    SensorDecodeBlock, SensorDecodeConfig,
};
pub use blocks::sensor_encode::{
    SENSOR_ENCODE_MAX_REPEATS, SENSOR_ENCODE_PACKETS, SensorEncodeBlock, SensorEncodeConfig,
};
pub use blocks::signal_stats::{
    SIGNAL_STATS_MAX_INTERVAL, SIGNAL_STATS_MAX_POINTS, SIGNAL_STATS_MIN_INTERVAL,
    SIGNAL_STATS_MIN_LEVEL, SignalLevelFigures, SignalPowerFigures, SignalShapeFigures,
    SignalStatsBlock, SignalStatsConfig, SignalStatsSample,
};
pub use blocks::snr_estimate::{
    BlindSnrFigures, SNR_ESTIMATE_FLOOR_DB, SNR_ESTIMATE_MAX_WINDOW, SNR_ESTIMATE_MIN_WINDOW,
    SnrEstimateBlindBlock, SnrEstimateBlock, SnrEstimateConfig, SnrEstimateConstellation,
};
pub use blocks::spectrum::{SpectrumBlock, SpectrumConfig, SpectrumSample, SpectrumWindow};
pub use blocks::spectrum_hold::{SpectrumHoldBlock, SpectrumHoldConfig};
pub use blocks::spectrum_reduce::{SpectrumReduceBlock, SpectrumReduceConfig};
pub use blocks::spectrum_smooth::{SpectrumSmoothBlock, SpectrumSmoothConfig};
pub use blocks::squelch::{SquelchBlock, SquelchConfig};
pub use blocks::ssb_demod::{SSB_DEMOD_CHUNK, SsbDemodBlock, SsbDemodConfig, SsbSideband};
pub use blocks::ssb_mod::{SSB_MOD_CHUNK, SsbModBlock, SsbModConfig};
pub use blocks::stereo_matrix::StereoMatrixBlock;
pub use blocks::stereo_pll::{StereoPllBlock, StereoPllConfig};
pub use blocks::subcarrier_demap::{
    CarrierRange, DemapOutput, Lcg, Permutation, SubcarrierDemapBlock, SubcarrierDemapConfig,
    SubcarrierDemapLanesBlock,
};
pub use blocks::subcarrier_map::{SubcarrierMapBlock, SubcarrierMapConfig};
pub use blocks::symbol_demap::{
    BitOrder, PSK8_GRAY, SymbolDemapBlock, SymbolDemapConfig, SymbolDemapConstellation,
    SymbolDemapElem,
};
pub use blocks::symbol_map::{
    SymbolMapBlock, SymbolMapConfig, SymbolMapConstellation, SymbolMapVariant,
};
pub use blocks::symbol_rate_estimate::{
    SYMBOL_RATE_ESTIMATE_MAX_AVERAGES, SYMBOL_RATE_ESTIMATE_MAX_FFT, SYMBOL_RATE_ESTIMATE_MAX_LAG,
    SYMBOL_RATE_ESTIMATE_MAX_LINES, SYMBOL_RATE_ESTIMATE_MIN_FFT, SymbolRateEstimateBlock,
    SymbolRateEstimateConfig, SymbolRateEstimateNonlinearity, SymbolRateFigures,
    SymbolRateLineFigures,
};
pub use blocks::symbol_sync::{SymbolSyncBlock, SymbolSyncConfig};
pub use blocks::to_complex::ToComplexBlock;
pub use blocks::to_lanes::{FrameSegment, Guard, ToLanesBlock, ToLanesConfig};
pub use blocks::viterbi::{VITERBI_MAX_BLOCK_BITS, ViterbiBlock, ViterbiCode, ViterbiConfig};
pub use chain::{CHAIN_DESCRIPTION, Chain};
pub use describe::{
    BlockDescription, LaneElem, Mutability, ParamDesc, ParamKind, ParamShape, PortDesc, PortType,
    Unit, all_descriptions,
};
pub use design::{BiquadResponse, DesignSpec, DesignWindow};
pub use drift::{DriftConfig, DriftController};
pub use error::{Error, Result};
pub use fork::{FORK_DESCRIPTION, Fork};
pub use lock_watch::{
    FrameWatch, LockAction, LockCheck, LockPolicy, LockState, LockTransition, LockWatch,
};
pub use param_map::{ParamMap, ParamPaths, ParamPathsMut};
pub use ports::{
    ChainEnd, ChainItem, Clocked, Frame, FrameIn, FrameOut, LANE_TAG_FRAME_START,
    LANE_TAG_INDEX_MASK, Lanes, LanesMut, LanesRef, Packets, Ports, StreamElem, Two,
};
pub use sample::{BlockReal, BlockSample, TunedElem};
pub use sdrk_core::kernels::costas::CostasConstellation;
pub use sdrk_core::kernels::equalize::{EqBlind, EqConstellation, EqMode};
pub use sdrk_core::kernels::moving_sum::MovingSumOutput;
pub use sdrk_core::kernels::symbol_sync::Ted;
pub use sdrk_proto::frame::Whitening;
pub use sdrk_proto::{Packet, PacketFlags};
pub use storage::{ARENA_ALIGN, AlignedBytes, ArenaStorage, Storage};
