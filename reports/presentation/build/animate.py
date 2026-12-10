"""Add a fade transition to every slide and entrance animations to shapes named A<order><fx>_*.

Shapes with the same order appear together; orders play one after another automatically
("after previous"), starting when the slide appears. fx: fade | wipe (from left).
"""
import re
import sys
import zipfile

SRC, DST = sys.argv[1], sys.argv[2]
NAME_RE = re.compile(r'<p:cNvPr id="(\d+)" name="A(\d\d)(fade|wipe)_[^"]*"')
TRANSITION = '<p:transition spd="med"><p:fade/></p:transition>'
DUR = {"fade": 400, "wipe": 400}
GAP = 60  # ms between groups


def effect(ids, spid, fx, node_type):
    i1, i2, i3 = ids
    if fx == "fade":
        preset, sub, filt = 10, 0, "fade"
    else:
        preset, sub, filt = 22, 8, "wipe(left)"
    return (
        f'<p:par><p:cTn id="{i1}" presetID="{preset}" presetClass="entr" presetSubtype="{sub}" fill="hold" nodeType="{node_type}">'
        f'<p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>'
        f'<p:set><p:cBhvr><p:cTn id="{i2}" dur="1" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst></p:cTn>'
        f'<p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl><p:attrNameLst><p:attrName>style.visibility</p:attrName></p:attrNameLst></p:cBhvr>'
        f'<p:to><p:strVal val="visible"/></p:to></p:set>'
        f'<p:animEffect transition="in" filter="{filt}"><p:cBhvr><p:cTn id="{i3}" dur="{DUR[fx]}"/>'
        f'<p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl></p:cBhvr></p:animEffect>'
        f'</p:childTnLst></p:cTn></p:par>'
    )


def timing(groups):
    nid = [3]

    def new():
        nid[0] += 1
        return nid[0]

    inner = []
    delay = 0
    for order in sorted(groups):
        members = groups[order]
        par_id = new()
        effs = []
        for k, (spid, fx) in enumerate(members):
            effs.append(effect((new(), new(), new()), spid, fx, "afterEffect" if k == 0 else "withEffect"))
        inner.append(f'<p:par><p:cTn id="{par_id}" fill="hold"><p:stCondLst><p:cond delay="{delay}"/></p:stCondLst>'
                     f'<p:childTnLst>{"".join(effs)}</p:childTnLst></p:cTn></p:par>')
        delay += max(DUR[fx] for _, fx in members) + GAP
    return (
        '<p:timing><p:tnLst><p:par><p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot"><p:childTnLst>'
        '<p:seq concurrent="1" nextAc="seek"><p:cTn id="2" dur="indefinite" nodeType="mainSeq"><p:childTnLst>'
        '<p:par><p:cTn id="3" fill="hold"><p:stCondLst><p:cond delay="indefinite"/><p:cond evt="onBegin" delay="0"><p:tn val="2"/></p:cond></p:stCondLst>'
        f'<p:childTnLst>{"".join(inner)}</p:childTnLst></p:cTn></p:par>'
        '</p:childTnLst></p:cTn><p:prevCondLst><p:cond evt="onPrev" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:prevCondLst>'
        '<p:nextCondLst><p:cond evt="onNext" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:nextCondLst></p:seq>'
        '</p:childTnLst></p:cTn></p:par></p:tnLst></p:timing>'
    )


zin = zipfile.ZipFile(SRC)
zout = zipfile.ZipFile(DST, "w", zipfile.ZIP_DEFLATED)
n_anim = 0
for item in zin.infolist():
    data = zin.read(item.filename)
    if re.fullmatch(r"ppt/slides/slide\d+\.xml", item.filename):
        xml = data.decode("utf-8")
        # pptxgenjs can give two shapes the same id (slide-number placeholder, tables): renumber
        counter = iter(range(2, 100000))
        xml = re.sub(r'<p:cNvPr id="\d+"', lambda m: f'<p:cNvPr id="{next(counter)}"', xml)
        groups = {}
        for m in NAME_RE.finditer(xml):
            groups.setdefault(int(m.group(2)), []).append((m.group(1), m.group(3)))
        extra = TRANSITION + (timing(groups) if groups else "")
        n_anim += sum(len(v) for v in groups.values())
        assert "</p:clrMapOvr>" in xml and "<p:timing" not in xml and "<p:transition" not in xml
        xml = xml.replace("</p:clrMapOvr>", "</p:clrMapOvr>" + extra, 1)
        data = xml.encode("utf-8")
    zout.writestr(item, data)
zout.close()
print("animated shapes:", n_anim)
