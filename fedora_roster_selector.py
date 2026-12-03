"""Select independently drafted fighters through the native character carousel."""

# Settled name labels from the two native roles, in native character-ID order.
_NAME_SIGNATURES = (
    0x126C001D7C001F7C001DF4003F72003F7C00065C0,
    0x1F7C003F5A00275E00255A003FFE001FFC1000141,
    0x6D0DBE7B8FDA7BAEDB73AE5A7F8F7E7F8FFE000000,
    0x1F68001D7E00357600257E003D7E103FFE101B001,
    0x2680003FC001FFC003FBC001FFC0007FC0001300,
    0x1B68001FFC0017FC0006B4003FF4001FFC001B280,
    0x1B7C003F5C003D5E003D5E003F7C001FFC0000000,
    0x2D96007FBE0073BE0073BF0077B9007FBE0004860,
    0x3E16FF7A3FFF7AAF3F3ABDFD7A3FFF7F3FBF220005,
    0x6D71FC7FF3FC1F9FDA369FDB36B2F37FF3FE0C2004,
    0x3400003E00003B00003B00006E00007C00000000,
    0x1B2C0017FE001FFE001D5A003F7E103F641001043,
    0xB48001FFC001DF4001FFC001FFC003F7C0000000,
    0x1F6C001D7E003DDE003F7A003F7E003F7E0018000,
    0x1FEC001FFC0016B40016FC001FFE001FFC0001200,
    0x1B58001FFC0017BC002FFC0037FC003FFC0018000,
)


def legal_choices(role, attacker=None):
    if role == "attacker":
        return tuple(range(1, 15))
    if role == "partner" and attacker in range(1, 15):
        return tuple(character for character in range(1, 17) if character != attacker)
    raise ValueError("Selecting an assist requires the local team's legal attacker ID")


def draft_team(rng):
    attacker = rng.choice(legal_choices("attacker"))
    return attacker, rng.choice(legal_choices("partner", attacker))


def name_signature(image):
    import cv2
    import numpy as np
    from navigation import _mask

    name = _mask(image, (26, 79, 177, 100), "white").astype(np.float32)
    cells = cv2.resize(name, (24, 7), interpolation=cv2.INTER_AREA)
    return int.from_bytes(np.packbits(cells > 0.20).tobytes(), "big")


def character_for_signature(signature):
    matches = [
        character for character, reference in enumerate(_NAME_SIGNATURES, 1)
        if (signature ^ reference).bit_count() <= 8
    ]
    return matches[0] if len(matches) == 1 else None


def visible_character(frame):
    from navigation import _screen

    return character_for_signature(name_signature(_screen(frame)))


def carousel_button(roster, current, target):
    if current not in roster or target not in roster:
        return None
    if current == target:
        return "circle"
    right = (roster.index(target) - roster.index(current)) % len(roster)
    return "right" if right <= len(roster) // 2 else "left"
