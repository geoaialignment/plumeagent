"""Draw the system figure and validate its rendered geometry (matplotlib only)."""
from pathlib import Path
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/et4-system-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.colors import to_rgba
from matplotlib.transforms import Bbox

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'manuscript/etarget_2026/figures/fig_system.png'
REPORT = ROOT / 'research/etarget4/codex_fig/result.md'
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'], 'font.size': 8, 'mathtext.fontset': 'stix'})
fig = plt.figure(figsize=(7.2, 5.2), dpi=300, facecolor='white')
ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 7.2), ylim=(0, 5.2))
ax.set_axis_off()
colors = dict(data='#0072B2', tools='#009E73', agent='#D55E00', verifier='#CC79A7', output='#E69F00', evaluation='#56B4E9', held='#999999')
boxes, texts, arrows = [], [], []

def text(x, y, label, owner=None, size=8, bold=False, ha='center', va='center', rotation=0):
    artist = ax.text(x, y, label, fontsize=size, fontweight='bold' if bold else 'normal', ha=ha, va=va, linespacing=1.12, rotation=rotation, zorder=4)
    texts.append((artist, owner))
    return artist

def box(name, x, y, w, h, kind, title=None, body=None, size=8):
    color = colors[kind]
    patch = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.045', facecolor=to_rgba(color, .18), edgecolor=color, linewidth=.9, zorder=2)
    ax.add_patch(patch)
    boxes.append((name, patch))
    if title:
        text(x+w/2, y+h-.075, title, name, 9.5, True, va='top')
    if body:
        text(x+w/2, y+h/2 if not title else y+.075, body, name, size, va='center' if not title else 'bottom')
    return patch

def arrow(points, color='#555555', dashed=False, head=True):
    from matplotlib.path import Path as MPath
    patch = FancyArrowPatch(path=MPath(points), arrowstyle='-|>' if head else '-', mutation_scale=7, linewidth=.75, linestyle=(0,(3,2)) if dashed else '-', color=color, zorder=1)
    ax.add_patch(patch)
    arrows.append(patch)

text(.775, 5.04, 'Inputs', size=9.5, bold=True)
text(2.805, 5.04, 'Domain tools (compute)', size=9.5, bold=True)
text(5.05, 5.04, 'LLM agent (chooses)', size=9.5, bold=True)
for name,y,h,label in [
    ('radiance',4.12,.48,'EMIT L1B\nradiance scenes'),
    ('masks',3.40,.56,'EMIT L2A quality\nmasks (aggregate flag)'),
    ('wind',2.85,.39,'ERA5 10 m wind'),
    ('outlines',2.19,.49,'OpenStreetMap\nlandfill outlines'),
    ('record',1.49,.54,'Active-face record\n(constructed in\nthe twin)')]:
    box(name,.10,y,1.35,h,'data',body=label,size=7.5)
    arrow([(1.45,y+h/2),(1.59,y+h/2)],head=False)
arrow([(1.59,1.76),(1.59,4.36)],head=False)
arrow([(1.59,4.36),(1.78,4.36)])
arrow([(1.59,2.70),(1.78,2.70)])
arrow([(1.59,1.90),(1.78,1.90)])
box('detector',1.78,4.08,2.05,.52,'tools','MAPL-EMIT detector','plume outline and head (origin point)',7.5)
box('model',1.78,3.20,2.05,.71,'tools','Head-error model,\nfitted at 41 landfills','$b$ = 314 m, $\\sigma_a$ = 233 m,\n$\\sigma_c$ = 188 m, $\\hat{\\pi}$ = 0.055',7.5)
box('association',1.78,2.32,2.05,.71,'tools','Association, Eq. (1)','β per head (probabilistic data\nassociation); distance rules also offered',7.5)
box('checks',1.78,1.49,2.05,.66,'tools','Checks','valid overpasses, 10–14 h local time,\nfitted range, IPCC likelihood terms',7.5)
for top,bottom in [(4.08,3.91),(3.20,3.03),(2.32,2.15)]:
    arrow([(2.805,top),(2.805,bottom)])
box('agent',4.28,3.03,1.62,1.57,'agent')
text(4.36,4.52,'Request: landfill name,\ncountry, point','agent',7.5,True,ha='left',va='top')
ax.plot([4.36,5.82],[4.25,4.25],color=colors['agent'],linewidth=.5,zorder=3)
# Separate number and body artists give every wrapped choice a hanging indent.
for number,y,label in [
    ('1',4.19,'identify the landfill\nor hand off'),
    ('2',3.95,'select valid overpasses'),
    ('3',3.82,'exclude flagged heads\nor keep them'),
    ('4',3.58,'choose association\nmethod and prior'),
    ('5',3.34,'revise after a new\noverpass')]:
    text(4.36,y,number,'agent',7.5,ha='left',va='top')
    text(4.48,y,label,'agent',7.5,ha='left',va='top')
arrow([(4.28,3.85),(3.83,3.85)])
text(4.05,3.96,'tool calls',size=7,va='bottom')
arrow([(3.83,3.23),(4.28,3.23)])
text(4.00,3.17,'tool outputs',size=7,va='top')
box('verifier',4.28,1.98,1.62,.88,'verifier','Verifier',"probabilities equal the tool's\n($\\pm 5\\times10^{-5}$); term contains the\nprobability; one return\nwith reasons",7.5)
arrow([(5.09,3.03),(5.09,2.86)])
box('statement',6.10,2.48,1.00,1.48,'output','Statement')
text(6.60,3.10,'β per head,\nsite probability,\nIPCC term,\nfitted-range\nstatus, data-quality\ncounts; or a\nhandoff with\nits reason','statement',7.5)
arrow([(5.90,2.60),(6.10,2.60)])
box('held',4.28,1.43,2.82,.40,'held',body='Held-out EMIT scenes, Jun–Aug 2026:\ntools applied without the LLM',size=7.5)
arrow([(4.28,1.64),(3.83,1.64)],color=colors['held'],dashed=True)
text(3.6,1.20,'Evaluation: semi-synthetic twin of 38 landfills',size=9.5,bold=True)
box('twin',.10,.10,2.03,.93,'evaluation',body='Real facilities, overpasses,\nwinds and masks; heads drawn\nunder known error laws',size=8)
box('laws',2.25,.10,2.13,.93,'evaluation',body='Error laws: fitted; wind-tercile;\nLES-derived (MicroHH 275 m\narea source → MAPL-EMIT)',size=8)
box('scores',4.50,.10,2.60,.93,'evaluation',body='Scores: Brier against truth vs base rate;\nstage cost of choices; action cost;\ntool-interface tests (neutral flag sentence,\nprobabilistic association only)',size=8)
# Scoring route stays in the right margin, clear of the held-out branch.
arrow([(7.10,2.60),(7.17,2.60),(7.17,.58),(7.10,.58)],dashed=True)
text(7.02,2.15,'scored against\nknown truth',size=7,rotation=90)


def validate():
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    tb = [(t, owner, t.get_window_extent(renderer)) for t,owner in texts]
    bb = {name:p.get_window_extent(renderer) for name,p in boxes}
    errors = []
    for i,(t,owner,b) in enumerate(tb):
        if not fig.bbox.contains(b.x0,b.y0) or not fig.bbox.contains(b.x1,b.y1):
            errors.append('Text outside canvas: '+t.get_text())
        for other,_,ob in tb[i+1:]:
            if b.overlaps(ob):
                errors.append('Text overlap: '+repr(t.get_text())+' / '+repr(other.get_text()))
        for name, bounds in bb.items():
            if name == owner:
                # Inset also protects text from the rounded corners and stroke.
                inset = 0.035 * fig.dpi
                if not (b.x0 >= bounds.x0+inset and b.x1 <= bounds.x1-inset and b.y0 >= bounds.y0+inset and b.y1 <= bounds.y1-inset):
                    errors.append('Text crosses box inset: '+name+' / '+repr(t.get_text()))
            elif b.overlaps(bounds):
                errors.append('Text intersects unrelated box: '+name+' / '+repr(t.get_text()))
        padded = Bbox.from_extents(b.x0-1.5,b.y0-1.5,b.x1+1.5,b.y1+1.5)
        for a in arrows:
            path = a.get_path().transformed(a.get_transform())
            # Inspect actual segments: compound arrow paths include CLOSEPOLY
            # placeholders, which are not drawn line segments.
            from matplotlib.path import Path as MPath
            previous = start = None
            hit = False
            for vertices, code in path.iter_segments(curves=False):
                point = vertices[-2:]
                if code == MPath.MOVETO:
                    previous = start = point
                elif code == MPath.CLOSEPOLY:
                    if previous is not None and start is not None:
                        hit |= MPath([previous, start]).intersects_bbox(padded, filled=False)
                    previous = start
                elif code == MPath.LINETO:
                    if previous is not None:
                        hit |= MPath([previous, point]).intersects_bbox(padded, filled=False)
                    previous = point
            if hit:
                errors.append('Arrow intersects text: '+repr(t.get_text()))
    return errors

if __name__ == '__main__':
    errors = validate()
    if errors:
        raise RuntimeError('\n'.join(errors))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, facecolor='white')
    # Repeat on the final canvas after saving; never crop or alter figure size.
    errors = validate()
    if errors:
        raise RuntimeError('\n'.join(errors))
    result = f'PASS: {len(texts)} text bounding boxes; 0 text overlaps, 0 box-edge violations, 0 unrelated-box intersections, 0 arrow–text collisions.'
    print(result)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with REPORT.open('a') as report:
        report.write('\n## Requested typography and label revision\n\n'
                     'Applied STIX mathtext, a bold request header and separator, '
                     'left-aligned choices with hanging indents, horizontal tool-arrow labels, '
                     'a vertically centred statement body, and a rotated scoring-arrow label.\n\n'
                     + result + '\n\n'
                     'Reran the same renderer-based overlap check before and after saving; '
                     'validation criteria are unchanged. Output remains 2160 × 1560 pixels at 300 dpi.\n')
