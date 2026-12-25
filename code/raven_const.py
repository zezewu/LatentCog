"""RAVEN attribute value mappings (from WellyZhang/RAVEN const.py) and XML parsing.

Used to turn each puzzle's symbolic annotation into (a) human-readable perception
metadata text for Stage-1 SFT grounding, and (b) dense attribute-vector labels for
the Stage-2 latent-space RL linear-prober consistency reward.
"""
import xml.etree.ElementTree as ET

# ---- integer -> semantic value tables (indices match the XML integer codes) ----
TYPE_VALUES  = ["none", "triangle", "square", "pentagon", "hexagon", "circle"]
SIZE_VALUES  = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
COLOR_VALUES = [255, 224, 196, 168, 140, 112, 84, 56, 28, 0]   # grayscale, higher idx = darker
ANGLE_VALUES = [-135, -90, -45, 0, 45, 90, 135, 180]
NUM_VALUES   = [1, 2, 3, 4, 5, 6, 7, 8, 9]

# cardinalities of each attribute -> used to size the linear-prober classification heads
ATTR_CARD = {
    "type":  len(TYPE_VALUES),
    "size":  len(SIZE_VALUES),
    "color": len(COLOR_VALUES),
    "angle": len(ANGLE_VALUES),
}

RULE_NAMES = ["Constant", "Progression", "Arithmetic", "Distribute_Three"]

# RAVEN's 7 figure configurations (parquet subset dir name -> short label)
CONFIGS = {
    "center_single": "Center",
    "distribute_four": "2x2Grid",
    "distribute_nine": "3x3Grid",
    "left_center_single_right_center_single": "Left-Right",
    "up_center_single_down_center_single": "Up-Down",
    "in_center_single_out_center_single": "Out-InCenter",
    "in_distribute_four_out_center_single": "Out-InGrid",
}


def parse_entities(metadata_xml):
    """Parse a RAVEN <Data> metadata XML string.

    Returns list of panels; each panel is a list of entity dicts with integer
    attribute codes {type,size,color,angle} and float bbox. RAVEN stores one
    <Panel> per matrix cell (8 context + 1 answer = 9), ordered row-major.
    """
    root = ET.fromstring(metadata_xml)
    panels = []
    for panel in root.iter("Panel"):
        ents = []
        for ent in panel.iter("Entity"):
            ents.append({
                "type":  int(ent.get("Type")),
                "size":  int(ent.get("Size")),
                "color": int(ent.get("Color")),
                "angle": int(ent.get("Angle")),
                "bbox":  [float(x) for x in ent.get("bbox").strip("[]").split(",")],
            })
        panels.append(ents)
    return panels


def panel_to_text(ents):
    """Render one panel's entities as a compact perceptual description string."""
    if not ents:
        return "empty"
    parts = []
    for e in ents:
        parts.append(
            f"{TYPE_VALUES[e['type']]} (size={SIZE_VALUES[e['size']]}, "
            f"color={COLOR_VALUES[e['color']]}, angle={ANGLE_VALUES[e['angle']]}deg)"
        )
    return f"{len(ents)} object(s): " + "; ".join(parts)


def structure_label(structure):
    """structure is like ['Scene','Singleton','Grid','Center_Single','/','/','/','/']."""
    toks = [t for t in structure[0] if t and t != "/"]
    return " > ".join(toks)


def context_panels_text(panels):
    """Human-readable description of the 8 context panels (matrix cells 0..7)."""
    lines = []
    for i, ents in enumerate(panels[:8]):
        r, c = i // 3, i % 3
        lines.append(f"  cell[{r},{c}]: {panel_to_text(ents)}")
    return "\n".join(lines)


def answer_panel_attr_vector(panels):
    """Dense per-attribute label vector for the correct answer panel (9th panel).

    Returns dict {attr: class_index} for the FIRST entity of the answer cell.
    This is the ground-truth target the latent linear-prober must recover from the
    model's latent thinking states (perception-probing consistency reward).
    For multi-entity configs we summarize with the first entity + object count.
    """
    ans = panels[8] if len(panels) > 8 else []
    if not ans:
        return {"type": 0, "size": 0, "color": 0, "angle": 0, "count": 0}
    e0 = ans[0]
    return {
        "type": e0["type"], "size": e0["size"],
        "color": e0["color"], "angle": e0["angle"],
        "count": min(len(ans), 9) - 1,   # 0-indexed count class
    }
