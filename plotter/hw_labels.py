"""Manual transcriptions of word crops (id -> text as it appears in the crop, incl. punctuation)."""
LABELS = {
    # page 3
    "p3r7w0": "Новый", "p3r8w0": "Земли", "p3r8w1": "столицы",
    "p3r9w0": "жений", "p3r9w2": "слушать", "p3r9w3": "поэта,", "p3r10w0": "широкий",
    "p3r10w1": "отклик", "p3r11w1": "родине", "p3r11w2": "достойные", "p3r12w1": ",успешно",
    "p3r13w0": "работать", "p3r13w1": "организованно,", "p3r13w3": "поиск", "p3r14w0": "информации",
    "p3r15w0": "каждый", "p3r15w1": "из", "p3r15w2": "нас", "p3r16w0": "дома", "p3r16w1": "внести",
    "p3r16w2": "достойный", "p3r17w1": "готовый",
}

# manual cut corrections (word-pixel x positions) where the automatic DP was off
CUTS = {
    "p3r10w0": [148, 172, 228, 286, 350, 455],                 # широкий
    "p3r11w2": [38, 75, 140, 178, 225, 294, 345, 450],        # достойные
}
