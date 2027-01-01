//! Closed captions carried in the video (CEA-608, in ATSC A/53 user data of H.264 and HEVC): read from the packets
//! (so hardware decoding keeps them, unlike frame side data), put in display order, and handed to FFmpeg's caption
//! decoder as a subtitle track of their own. This module parses untrusted bytes: bounded, and it never panics.

use std::collections::BTreeMap;
use std::time::Duration;

use crate::colour_parse::{sei_messages, split_nal_units, unescape};

/// More caption bytes than a frame carries (31 triplets) are cut.
const MAX_TRIPLETS: usize = 31;
/// Captions waiting for their frame: more than this means frames stopped coming out; the oldest go.
const MAX_PENDING: usize = 600;

/// The A/53 caption triplets (`cc_valid|cc_type`, two bytes) in a packet of `codec` ("h264" or "hevc"), with NAL
/// units prefixed by `length_size` bytes, or start codes when `None`.
pub(crate) fn cc_data(packet: &[u8], codec: &str, length_size: Option<usize>) -> Vec<u8> {
    let hevc = match codec {
        "h264" => false,
        "hevc" => true,
        _ => return Vec::new(),
    };
    let mut out = Vec::new();
    for nal in split_nal_units(packet, length_size) {
        let (is_sei, header) = match (hevc, nal.first()) {
            (false, Some(b)) => (b & 0x1F == 6, 1),
            (true, Some(b)) => (((b >> 1) & 0x3F) == 39, 2),
            (_, None) => (false, 0),
        };
        if !is_sei {
            continue;
        }
        let Some(body) = nal.get(header..) else {
            continue;
        };
        let body = unescape(body);
        for message in sei_messages(&body) {
            if message.payload_type == 4 {
                if let Some(triplets) = a53_triplets(message.payload) {
                    let room = (MAX_TRIPLETS * 3).saturating_sub(out.len());
                    out.extend_from_slice(
                        triplets.get(..triplets.len().min(room)).unwrap_or_default(),
                    );
                }
            }
        }
    }
    out
}

/// The caption triplets of an ITU-T T.35 message, when it's ATSC A/53 caption data ("GA94", type 3).
fn a53_triplets(payload: &[u8]) -> Option<&[u8]> {
    let (head, rest) = (payload.get(..9)?, payload.get(9..)?);
    if head.get(..7)? != [0xB5, 0x00, 0x31, b'G', b'A', b'9', b'4'] || head.get(7)? != &0x03 {
        return None;
    }
    let flags = *head.get(8)?;
    if flags & 0x40 == 0 {
        return None;
    }
    let count = usize::from(flags & 0x1F);
    // After the flags: one reserved byte, then the triplets.
    rest.get(1..1 + count * 3)
}

/// Whether the triplets carry CEA-608 text or commands (field 1 or 2), not only padding.
pub(crate) fn has_608(triplets: &[u8]) -> bool {
    triplets.as_chunks::<3>().0.iter().any(|&[flags, a, b]| {
        flags & 0x04 != 0 && flags & 0x03 <= 1 && (a & 0x7F != 0 || b & 0x7F != 0)
    })
}

/// The length prefix of an H.264 stream's packets, from its `avcC` record (`None`: start codes, as in MPEG-TS).
pub(crate) fn h264_length_size(extradata: &[u8]) -> Option<usize> {
    (extradata.first() == Some(&1))
        .then(|| extradata.get(4).map(|b| usize::from(b & 3) + 1))
        .flatten()
}

/// Caption bytes from packets in decode order, given out in display order as frames come out of the decoder.
#[derive(Default)]
pub(crate) struct Reorder {
    pending: BTreeMap<Duration, Vec<u8>>,
}

impl Reorder {
    pub(crate) fn push(&mut self, pts: Duration, triplets: Vec<u8>) {
        if triplets.is_empty() {
            return;
        }
        self.pending.insert(pts, triplets);
        while self.pending.len() > MAX_PENDING {
            self.pending.pop_first();
        }
    }

    /// The captions of every frame up to `shown` (its time), in order.
    pub(crate) fn up_to(&mut self, shown: Duration) -> Vec<(Duration, Vec<u8>)> {
        let later = self.pending.split_off(&(shown + Duration::from_nanos(1)));
        std::mem::replace(&mut self.pending, later)
            .into_iter()
            .collect()
    }

    pub(crate) fn clear(&mut self) {
        self.pending.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An H.264 SEI NAL (start code) carrying `pairs` of CEA-608 field-1 bytes.
    pub(crate) fn sei_nal(pairs: &[[u8; 2]]) -> Vec<u8> {
        let mut t35 = vec![
            0xB5,
            0x00,
            0x31,
            b'G',
            b'A',
            b'9',
            b'4',
            0x03,
            0x40 | pairs.len() as u8,
            0xFF,
        ];
        for p in pairs {
            t35.extend_from_slice(&[0xFC, p[0], p[1]]);
        }
        t35.push(0xFF);
        let mut nal = vec![0, 0, 0, 1, 0x06, 4, t35.len() as u8];
        nal.extend_from_slice(&t35);
        nal.push(0x80);
        nal
    }

    #[test]
    fn captions_are_read_from_an_h264_packet() {
        let mut packet = sei_nal(&[[0x94, 0x20], [0xC8, 0xC5]]);
        packet.extend_from_slice(&[0, 0, 0, 1, 0x65, 0x88, 0x84]);
        let cc = cc_data(&packet, "h264", None);
        assert_eq!(cc, [0xFC, 0x94, 0x20, 0xFC, 0xC8, 0xC5]);
        assert!(has_608(&cc));
        assert!(!has_608(&[0xFC, 0x80, 0x80]), "padding only");
        assert!(cc_data(&packet, "vp9", None).is_empty());
    }

    #[test]
    fn other_user_data_is_not_captions() {
        let mut nal = sei_nal(&[[0x94, 0x20]]);
        nal[10] = b'X';
        assert!(cc_data(&nal, "h264", None).is_empty());
    }

    #[test]
    fn captions_come_out_in_display_order() {
        let ms = Duration::from_millis;
        let mut r = Reorder::default();
        r.push(ms(80), vec![3]);
        r.push(ms(0), vec![1]);
        r.push(ms(40), vec![2]);
        assert_eq!(r.up_to(ms(40)), [(ms(0), vec![1]), (ms(40), vec![2])]);
        assert_eq!(r.up_to(ms(80)), [(ms(80), vec![3])]);
        assert!(r.up_to(ms(200)).is_empty());
    }

    /// Mangled packets (a deterministic generator): parsing never panics and never gives more than a frame's worth.
    #[test]
    fn any_bytes_parse_without_panicking() {
        let mut state: u64 = 0x2545_F491_4F6C_DD1D;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let base = sei_nal(&[[0x94, 0x20], [0xC8, 0xC5], [0x94, 0x2F]]);
        for _ in 0..20_000 {
            let mut p = base.clone();
            for _ in 0..(next() % 6) {
                let i = (next() as usize) % p.len();
                p[i] = next() as u8;
            }
            p.truncate((next() as usize) % (p.len() + 1));
            for (codec, size) in [
                ("h264", None),
                ("hevc", None),
                ("h264", Some(4)),
                ("hevc", Some(2)),
            ] {
                assert!(cc_data(&p, codec, size).len() <= MAX_TRIPLETS * 3);
            }
        }
    }
}
