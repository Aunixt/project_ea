"""Typeset the team's edited report. Each level-one heading starts a page."""
import re
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path('output/course_final')
W, H = A4
X = 43
WIDTH = W - 2 * X
INK, ACCENT, GREY = '#18344B', '#00776F', '#476277'


def width(s, size, font='Body'):
    return pdfmetrics.stringWidth(s, font, size)


def lines(s, size, limit):
    line = ''
    for word in re.findall(r'[A-Za-z0-9._/*±%+-]+|.', s):
        if width(line + word, size) > limit and word not in '。；、，）！？》':
            if line.endswith(('（', '《')):
                yield line[:-1]
                line = line[-1]
            else:
                yield line.rstrip()
                line = ''
        line += word if line else word.lstrip()
    yield line


def draw_page(c, index, total, page, scale, paint):
    def write(x, top, s, size, font='Body', color=INK):
        if paint:
            c.setFont(font, size)
            c.setFillColor(color)
            c.drawString(x, H-top-size, s)

    def rect(x, top, w, h, color):
        if paint:
            c.setFillColor(color)
            c.rect(x, H-top-h, w, h, fill=1, stroke=0)

    title, *blocks = page.split('\n\n')
    if paint:
        c.bookmarkPage(str(index))
        c.addOutlineEntry(title, str(index))
    write(X, 25, '具身智能与通用智能体     /     课程期末大作业     /     题目 A', 9, 'Bold', ACCENT)
    write(W-X-42, 25, '第三小组', 9, 'Bold', ACCENT)
    rect(X, 45, WIDTH, 1.4, ACCENT)
    rect(X, H-47, WIDTH, .55, '#BAD0D4')
    write(X, H-36, '移动机器人避障导航    /    IR-SIM  2.12.1', 8.6, color=GREY)
    write(W-X-35, H-36, f'{index:02} / {total:02}', 8.6, 'Bold', GREY)
    size = 28 if index == 1 else 21
    write(X, 59, title, size, 'Bold')
    y = 59 + size + 15
    for block in blocks:
        if block.startswith('#'):
            level, heading = block.split(' ', 1)
            sz = (16 if level == '##' else 13) * scale
            y += 5 * scale
            write(X, y, heading, sz, 'Bold', ACCENT)
            y += sz + 10 * scale
        elif block.startswith('|'):
            rows = [line.strip('|').split('|') for line in block.splitlines()]
            del rows[1]
            rows = [[v.strip() for v in row] for row in rows]
            sz = 9.8 * scale
            spans = [max(width(v, sz, 'Bold') for v in col)+10 for col in zip(*rows, strict=True)]
            if sum(spans) > WIDTH:
                sz *= WIDTH / sum(spans)
            extra = (WIDTH-sum(spans))/len(spans)
            spans = [v+extra for v in spans]
            h = 22.6 * scale
            for i, row in enumerate(rows):
                rect(X, y, WIDTH, h, INK if not i else ('#E9F3F3' if i % 2 else '#F7F9FB'))
                x = X
                for j, (cell, space) in enumerate(zip(row, spans)):
                    font = 'Body' if i else 'Bold'
                    length = width(cell, sz, font)
                    assert length < space-3, cell
                    left = x+6 if not j else x + (space-length)/2
                    write(left, y+(h-sz)/2-1, cell, sz, font, INK if i else '#FFFFFF')
                    x += space
                y += h
            y += 10 * scale
        elif block.startswith('!['):
            path = ROOT / block.split('](')[1].rstrip(')')
            img = ImageReader(str(path))
            a, b = img.getSize()
            w = WIDTH * min(1, scale)
            h = w*b/a
            if paint:
                c.drawImage(img, (W-w)/2, H-y-h, w, h, mask='auto')
            y += h + 7
        else:
            note = block.startswith('> ')
            sz = (9.6 if note else 11.1) * scale
            left = 11 if note else 0
            start = y
            for line in lines(block.removeprefix('> '), sz, WIDTH-left-6):
                write(X+left, y, line, sz, color=GREY if note else INK)
                y += sz*1.61
            if note:
                rect(X, start, 2, y-start-3, ACCENT)
            y += 9 * scale
    return y


def main():
    for name, file in [('Body', 'msyh.ttc'), ('Bold', 'msyhbd.ttc')]:
        pdfmetrics.registerFont(TTFont(name, 'C:/Windows/Fonts/' + file))
    pages = re.split(r'^# ', (ROOT/'报告正文.md').read_text(encoding='utf8').strip(), flags=re.M)[1:]
    pdf = Canvas(str(ROOT/'项目研究报告.pdf'), pagesize=A4, invariant=True)
    pdf.setTitle('移动机器人避障导航 · 多策略实现与统一实验评估')
    pdf.setAuthor('第三小组 · 蒋锦豪、石禾言、肖健、徐贤天')
    for i, page in enumerate(pages, 1):
        page = page.strip().replace('\n## ', '\n\n## ').replace('\n\n\n', '\n\n')
        for n in range(112, 78, -1):
            if draw_page(pdf, i, len(pages), page, n/100, False) < H-54:
                break
        else:
            raise ValueError(f'Page {i} is too long')
        end = draw_page(pdf, i, len(pages), page, n/100, True)
        print(i, n, round(end))
        pdf.showPage()
    pdf.save()


if __name__ == '__main__':
    main()
