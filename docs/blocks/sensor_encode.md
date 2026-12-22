# sensor_encode

## Contract

- No kernel. Per reading packet: the parse of the JSON text (`Reading::from_json`; `time`, `freq_MHz`, `rssi_dB`, `mic` and `repeats` are ignored), the encoder of its `model` (`sdrk_proto::sensors::encoder_by_model`; a value rounded to the resolution of the device) and the train at 1 MHz (one sample per microsecond, all repeats in one train, the last gap 0), cut by `pulses::packets` into packets of at most 30 pairs with `CONTINUED` and the index of the reading packet. `repeats` 0 takes the device's `default_repeats`. `SensorEncodeConfig` holds the build parameter.
- Timing `Packets` with `max_per_input` `SENSOR_ENCODE_PACKETS` (a train of at most 1200 pairs is at most 40 packets, an upper bound), so the packet stream behind it has the nominal rate `rate in * 40`. The storage holds the pairs of one train. The readings are `encoded`, `invalid`, `unknown_model`, `rejected` and `too_long`.

## Decisions

- **B-sensor_encode-1 One packet is the JSON text of one reading, and its train is written whole or not at all:** the block waits for room for the whole train and otherwise consumes nothing, so the packets of a train stay together. A packet that cannot be sent is consumed and counted: `invalid` (not the JSON of a reading), `unknown_model`, `rejected` (a value out of range, a field the device does not carry, a missing field) and `too_long` (more than 1200 pairs). The bound of 40 packets per reading sizes the packet stream, so a flow that feeds `sensor_encode` sets `settings.max_chunk` to 256. Trains pile up in the packet stream while no clock runs (`push_packets` then fails with `OutputFull`), so the transmitter works in pull mode.
- **B-sensor_encode-2 The transmit route `sensor_encode` -> `pulse_key` is two kinds and no change of the scheduler:** the packets of a node already reach port `b` of a clocked node; both nodes stay in one group (packets cannot cross groups); `sensor_encode` keeps the index of the reading and `pulse_key` ignores it. In pull mode the reading input is not in the clock path of the output, so the application pushes the reading packets between two pulls.
