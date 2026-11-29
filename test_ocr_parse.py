"""
Benchmark / unit test for the OCR text parsing in ocr_read.py (lecturer tip WS6: test the regular expressions
on a benchmark). Each case is a text line as EasyOCR returned it on our 14_55 crops, with the values a human
reads in it. Add a case every time you find a new failure.

    python test_ocr_parse.py
"""
from ocr_read import parse_line

# (OCR line, expected years, expected tares, is a sticker)
CASES = [
    ("10.7-KG",              set(),  {10.7}, False),
    ("KG-2034",              {2034}, set(),  False),
    ("15. 9kG",              set(),  {15.9}, False),   # one stamp split in two pieces, joined per line
    ("15 . 9kG",             set(),  {15.9}, False),
    ("11.,5k",               set(),  {11.5}, False),   # double punctuation
    ("10.8 K6=",             set(),  {10.8}, False),   # G read as 6
    ("TARA 10,6 KG",         set(),  {10.6}, False),   # comma decimal
    ("2O37",                 {2037}, set(),  False),   # letter O read instead of zero
    ("20 34",                {2034}, set(),  False),   # year split in two pieces
    ("UN1965",               set(),  set(),  False),   # gas code, not a year
    ("UN 1965 P1SY",         set(),  set(),  False),
    ("PROPAAN 10.5 KG",      set(),  set(),  True),    # sticker = NET weight, never the tare
    ("Butaan 12,5 kg",       set(),  set(),  True),
    ("TARA 10.9 KG PROPAAN", set(),  {10.9}, True),    # tare and sticker on one line: keep the real tare
    ("TARA 2030 10 J9Kc",    {2030}, {10.9}, False),   # decimal point lost before KG
    ("€15 PROPAAN",          set(),  set(),  True),
    ("16.26",                set(),  set(),  False),   # two decimals: not a tare format
    ("10.49",                set(),  set(),  False),
    ("1900",                 set(),  set(),  False),   # placeholder year, out of range
    ("2077",                 set(),  set(),  False),   # out of range (2000-2045)
    ("5.8",                  set(),  set(),  False),   # leading 1 lost (15.8): outside 9-20 kg
    ("28.2",                 set(),  set(),  False),
    ("PRIMAGAZ",             set(),  set(),  False),
    # second print layout "TARE 10.64KG 2039" (14_43 / 14_55 v5 logs): two decimals, lost point, leading 1 misread
    ("TARE 10.64KG 2039",    {2039}, {10.64}, False),
    ("TARE 1064K6",          set(),  {10.64}, False),  # point lost, G read as 6
    ("TARE '1054",           set(),  {10.54}, False),  # TARE directly before, no KG
    ("105 KG",               set(),  {10.5},  False),  # one-decimal tare, point lost, KG directly after
    ("10.8 KG-2033",         {2033}, {10.8},  False),  # first layout still read once
    ("70.8 'KG-2033",        {2033}, {10.8},  False),  # leading 1 read as 7
    ("J0.8 KG",              set(),  {10.8},  False),  # leading 1 read as J
    ("PROPAAN 10.50 KG",     set(),  set(),   True),   # sticker net weight, also with two decimals
    ("UN1965 10.49 01.04",   set(),  set(),   False),  # numbers on the UN line, no KG / TARE: not a tare
    ("U1965 ' 1049 01.04 TARE_ 10616,", set(), set(), False),   # real OCR line: no tare in it
    ("TARE 10616",           set(),  set(),   False),  # five digits: not a tare
    ("UN 1965 KG",           set(),  set(),   False),  # UN number must never become 19.65 kg
    ("1965 KG",              set(),  set(),   False),
    ("2039 KG",              {2039}, set(),   False),  # year in front of KG: a year, not a 20.39 / 39 kg tare
]


def main():
    fails = 0
    for text, ey, et, es in CASES:
        y, t, s, _ = parse_line(text)
        ok = (y == ey) and (t == et) and (s == es)
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {text!r:24s} years {sorted(y)!s:10s} tares {sorted(t)!s:8s} sticker {s}"
              + ("" if ok else f"   expected {sorted(ey)} {sorted(et)} {es}"))
    print(f"\n{len(CASES) - fails}/{len(CASES)} cases pass")
    raise SystemExit(1 if fails else 0)


if __name__ == "__main__":
    main()