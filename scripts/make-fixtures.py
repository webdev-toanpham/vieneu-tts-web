"""Expected outputs of VieNeu-TTS's own text pipeline, for the tests of its TypeScript port
(src/text.ts, src/tokenizer.ts). Run from a VieNeu-TTS checkout, with its environment:

    cd path/to/VieNeu-TTS && .venv/bin/python path/to/vieneu-tts-web/scripts/make-fixtures.py

Writes test/fixtures/text.json.
"""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "src")
from tokenizers import Tokenizer  # noqa: E402
from vieneu_utils import core_utils as cu  # noqa: E402
from vieneu_utils import phonemize_text as pt  # noqa: E402

here = Path(__file__).resolve().parent
out = here / "../test/fixtures/text.json"
tokenizer_json = here / "../src/assets/tokenizer.json"

TEXTS = [
    "Buổi sáng hôm ấy, sương mù phủ kín cả thung lũng. Minh đứng trước hiên nhà, nhìn ra con đường đất đỏ dẫn xuống chợ phiên. Tiếng gà gáy vọng lại từ phía bên kia đồi, xen lẫn tiếng suối chảy róc rách.",
    "Cậu bước chậm rãi, đếm từng bậc đá. Một, hai, ba… Đến bậc thứ mười bảy thì cậu dừng lại, vì nghe thấy tiếng ai đó gọi tên mình từ rất xa.",
    "Chương 1\nSương sớm\nBà nội vẫn thường kể rằng ngày xưa, khi làng còn chưa có điện, người ta đọc sách bên ngọn đèn dầu.",
    'Có phải anh muốn nói kiểu như: "Rồi sao nữa? Mình phải làm đến bao giờ?", đúng không anh?',
    "Ông lão mỉm cười (ông vẫn thế!) rồi lắc đầu. \"Thế à?\" — ông hỏi lại.",
    "Một dấu ngoặc lạc \"không bao giờ đóng. Câu thứ hai vẫn phải tách ra. Câu thứ ba cũng vậy.",
    "Xem chú thích[1] ở cuối sách. Cô ấy bật cười [cười] rồi quay đi.",
    "Anh thở dài [thở dài]. Rồi im lặng hồi lâu [hắng giọng], anh nói tiếp.",
    "Được.",
    "Vâng.\nKhông sao đâu.",
    "Hẹn gặp lúc 7h30 sáng ngày 12/03/2025 tại TP.HCM, giá chỉ 1.500.000đ, giảm 45,5% so với tháng trước.",
    "Tôi dùng Facebook và email mỗi ngày, đôi khi cả Zoom meeting với đồng nghiệp ở Singapore.",
    "Xem chi tiết tại https://example.com/tin-tuc hoặc gửi thư về abc.xyz@gmail.com.",
    "Thế kỷ XX chứng kiến hai cuộc chiến tranh thế giới, và năm 2031 sẽ là một năm đặc biệt.",
    ("Trong suốt những năm tháng tuổi thơ, cậu bé đã cùng bà nội đi qua biết bao nhiêu phiên chợ, "
     "từ phiên chợ đầu năm đông vui náo nhiệt cho đến những phiên chợ cuối năm lạnh giá, "
     "và mỗi lần như thế cậu lại được nghe bà kể về những câu chuyện xưa cũ của làng mà "
     "cậu chưa từng được nghe ở bất kỳ đâu khác trên đời, nhưng cậu vẫn muốn nghe mãi không thôi "
     "vì giọng bà ấm áp như ngọn lửa trong bếp vào những đêm mưa phùn kéo dài."),
    "Nhưng rồi sau khi trời tạnh, cậu lại chạy ra đồng; và khi mặt trời lên cao, cậu mới chịu về nhà: mệt nhoài, lấm lem, nhưng vui vẻ.",
    "A.\nB.\nC.",
]

# Sentence packing on raw sentences, with small limits to exercise the cutting rules.
PACK = [
    (pt._normalized_sentences_by_para(TEXTS[14], skip_normalize=True)[0], 256),
    (pt._normalized_sentences_by_para(TEXTS[14], skip_normalize=True)[0], 80),
    (pt._normalized_sentences_by_para(TEXTS[15], skip_normalize=True)[0], 60),
    (["năm hai nghìn không trăm ba mươi mốt là năm đầu tiên mà mọi người đều có thể đến đó vui chơi thoả thích"], 40),
    (["sau khi về nhà thì trời mưa to cho đến khi tối mịt và rồi mọi người đi ngủ sớm"], 30),
    (["Ngắn.", "Cũng ngắn.", "Một câu dài hơn một chút để thử gộp.", "Cuối."], 40),
]

# Short-chunk merging on hand-made chunk lists.
MERGE = [
    (["Chương một.", "Nội dung chương rất dài ở đây, đủ dài để không bị gộp.", "Hết."], ["para", "sentence"], 20),
    (["A.", "B.", "C."], ["para", "para"], 20),
    (["Một câu đủ dài để đứng riêng một mình.", "Ừ,", "rồi sao nữa thì kể tiếp đi chứ."], ["sentence", "minor"], 20),
]

PHONEME_STRINGS = [
    "bˈuə4j sˈaːɜŋ hˈom ˈəɪɜ, sˈyəŋ mˈu2 fˈu4 kˈiɜn kˈaː4 tˈuŋ lˈu5ŋ.",
    "ɗˈyəɜc.",
    "kwˈaːɜ.",
    "<en>kɹiːˈeɪt</en> <en>kəmpjˈuːɾɚ</en> <en>ɹˈeɪdɪˌoʊ</en>.",
    "<|emotion_1|>.",
    "kˈo ˈəɪɜ bˈəɜt̪ kˈyə2j <|emotion_1|> ɹˈo2j kwˈaj ɗˈi.",
    "",
    "ʔ.",
]

tok = Tokenizer.from_file(str(tokenizer_json))

fixture = {
    "source": {
        "vieneu": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "sea_g2p": __import__("importlib.metadata").metadata.version("sea-g2p"),
    },
    "sentences": [{"text": t, "sentences": cu.split_into_sentences(t)} for t in TEXTS],
    "pack": [{"sentences": s, "maxChars": m, "chunks": cu.pack_sentences_into_chunks(list(s), m)} for s, m in PACK],
    "merge": [
        {"chunks": c, "gaps": g, "minChars": n, "out": list(pt._merge_short_chunks(list(c), list(g), n))}
        for c, g, n in MERGE
    ],
    "phonemeStrings": [
        {
            "phonemes": p,
            "syllables": cu.syllable_count(p),
            "maxFrames": cu.max_expected_frames(p),
            "ids": tok.encode(p, add_special_tokens=False).ids,
        }
        for p in PHONEME_STRINGS
    ],
    # End to end (needs sea-g2p): text -> chunks + gaps -> phonemes -> frame cap -> token ids.
    "texts": [],
}
for t in TEXTS:
    chunks, gaps = pt.normalize_to_chunks_v3_with_gaps(t, max_chars=256)
    entry = {"text": t, "chunks": chunks, "gaps": gaps, "phonemes": [], "maxFrames": [], "ids": []}
    for c in chunks:
        ph = pt.phonemize_text_with_emotions(c)
        entry["phonemes"].append(ph)
        entry["maxFrames"].append(cu.max_expected_frames(ph))
        entry["ids"].append(tok.encode(ph, add_special_tokens=False).ids)
    fixture["texts"].append(entry)

out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(fixture, ensure_ascii=False, indent=1) + "\n")
print(f"wrote {out.resolve()} ({len(TEXTS)} texts)")
