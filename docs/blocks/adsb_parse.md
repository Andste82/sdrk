# adsb_parse

## Contract

- No kernel. Per frame `sdrk_proto::adsb::parse` (the CRC-24, the message field, the global CPR decoding of `adsb::cpr_global`, the local one of `adsb::cpr_local`) and the JSON text; one packet per decoded extended squitter with `CRC_OK` and the index of the frame. A frame that is not an extended squitter, a damaged one or a type code not decoded gives no packet (`ignored`, `undecoded`).
- The table of the last even and odd position frame of `ADSB_PARSE_AIRCRAFT` aircraft is the only state; `AdsbParseConfig` holds the build parameters. The packet stream keeps the nominal rate of the frame stream.

## Decisions

- **B-adsb_parse-1 A table of aircraft for the global CPR decoding.** A position gets `lat`/`lon` by the global decoding when the other frame of its aircraft is at most `max_age_s` away, otherwise by the local decoding with `ref_lat`/`ref_lon`, otherwise none; a new aircraft takes an empty entry or the one with the oldest last frame. The reference is used when `ref_lat` or `ref_lon` is not 0 (an optional parameter has no form in the block description, so there is no switch). The JSON keys are those of dump1090 where one exists; `time` is the frame index over 2 MS/s, the rate `adsb_decode` accepts. A small block that reads what `adsb_decode` emits; the global decoding needs the previous frame of the aircraft.
