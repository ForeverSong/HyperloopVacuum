"""Text runs of a matplotlib PDF page with their positions (for editing figures that cannot be redrawn).

matplotlib writes each text run as  BT /Fk size Tf  x y Td  [..] TJ  ET  (possibly with a Tm for
rotated text), fonts with Identity-H encoding where the character code is the Unicode code point.
"""
from pypdf import PdfReader
from pypdf.generic import ContentStream, ByteStringObject, TextStringObject


def decode(arr):
    s = ""
    for x in arr:
        if isinstance(x, (ByteStringObject, TextStringObject)):
            b = bytes(x) if isinstance(x, ByteStringObject) else x.original_bytes
            s += "".join(chr(int.from_bytes(b[i:i + 2], "big")) for i in range(0, len(b) - 1, 2))
    return s


def text_runs(page, reader=None):
    """List of dict(i_bt, i_et, font, basefont, size, x, y, text) in page coordinates (pt).
    Handles the 'q a b c d e f cm' that matplotlib puts around text with a transform."""
    fonts = {k: v.get_object()["/BaseFont"] for k, v in page["/Resources"]["/Font"].items()}
    cs = ContentStream(page.get_contents(), reader)
    runs, stack, ctm = [], [], (1, 0, 0, 1, 0, 0)
    cur = None
    for i, (ops, op) in enumerate(cs.operations):
        if op == b"q":
            stack.append(ctm)
        elif op == b"Q":
            ctm = stack.pop() if stack else (1, 0, 0, 1, 0, 0)
        elif op == b"cm":
            a, b, c, d, e, f = [float(v) for v in ops]
            A, B, C, D, E, F = ctm
            ctm = (a * A + b * C, a * B + b * D, c * A + d * C, c * B + d * D, e * A + f * C + E, e * B + f * D + F)
        elif op == b"BT":
            cur = dict(i_bt=i, x=0.0, y=0.0, text="", font=None, size=None, ctm=ctm, rot=False)
        elif op == b"Tf" and cur is not None:
            cur["font"], cur["size"] = ops[0], float(ops[1])
            cur["basefont"] = str(fonts.get(ops[0], ""))
        elif op == b"Td" and cur is not None:
            cur["x"] += float(ops[0]); cur["y"] += float(ops[1])
        elif op == b"Tm" and cur is not None:
            a, b, c, d, e, f = [float(v) for v in ops]
            cur["x"], cur["y"], cur["rot"] = e, f, abs(b) > 1e-6
        elif op in (b"TJ", b"Tj") and cur is not None:
            cur["text"] += decode(ops[0] if op == b"TJ" else [ops[0]])
        elif op == b"ET" and cur is not None:
            A, B, C, D, E, F = cur["ctm"]
            x, y = cur["x"], cur["y"]
            cur["X"], cur["Y"] = A * x + C * y + E, B * x + D * y + F
            cur["i_et"] = i
            runs.append(cur)
            cur = None
    return runs, cs


if __name__ == "__main__":
    import sys
    r = PdfReader(sys.argv[1])
    pg = r.pages[0]
    print("mediabox", [float(v) for v in pg.mediabox])
    runs, _ = text_runs(pg, r)
    for t in runs:
        if len(sys.argv) < 3 or sys.argv[2] in t["text"] or sys.argv[2] == "all":
            print(f"{t['X']:8.2f} {t['Y']:8.2f}  {t['size']:5.2f}  {t['basefont']:32s} {t['text']!r}")
