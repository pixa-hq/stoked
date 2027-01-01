//! `stoked steps`: every step of a shot and every setting it takes. Names, kinds, defaults and most of the text are
//! read out of the engine's own source, which this program holds, so a setting that is new there is here too. `MORE`
//! adds units, ranges and what the source does not say; a test sees to it that none is missing.
use std::fmt::Write;
use stoked_core::{Diagnostic, diag::perhaps};

const STEPS: &str = include_str!("../../rigs/src/steps.rs");
const GAS: &str = include_str!("../../rigs/src/gas.rs");
const WATER: &str = include_str!("../../rigs/src/water.rs");
const SHEET: &str = include_str!("../../rigs/src/sheet.rs");
const SHALLOW: &str = include_str!("../../sim/src/sheet.rs");
const GRAINS: &str = include_str!("../../rigs/src/grains.rs");
const SOFT: &str = include_str!("../../rigs/src/soft.rs");
const BREAKS: &str = include_str!("../../rigs/src/breaks.rs");
const MATTER: &str = include_str!("../../sim/src/grains.rs");
const PROGRAM: [&str; 2] =
    [include_str!("../../sim/src/program_head.metal"), include_str!("../../sim/src/program_tools.metal")];

/// A group of settings: its name here, where it is written in a shot, the source that holds it, and how it begins
/// there.
struct Group {
    name: &'static str,
    about: &'static str,
    text: &'static str,
    head: &'static str,
}
const GROUPS: [Group; 21] = [
    Group { name: "shot", about: "the shot file itself", text: STEPS, head: "pub struct Shot {" },
    Group {
        name: "look",
        about: "`look` of the shot: how the picture is developed; changing it simulates nothing anew",
        text: STEPS,
        head: "pub struct Look {",
    },
    Group {
        name: "fracture",
        about: "cut closed, convex objects into pieces that are glued where they touch",
        text: STEPS,
        head: "    Fracture {",
    },
    Group {
        name: "rigid",
        about: "let the pieces of a fracture step break apart, fall and collide",
        text: STEPS,
        head: "    Rigid {",
    },
    Group {
        name: "charge",
        about: "one of `charges` of a rigid step: cuts, throws or crushes what is in a box, and lets off gas",
        text: STEPS,
        head: "pub struct Charge {",
    },
    Group { name: "joint", about: "one of `joints` of a rigid step", text: STEPS, head: "pub struct Joint {" },
    Group { name: "debris", about: "`debris` of a rigid step", text: BREAKS, head: "pub struct Debris {" },
    Group {
        name: "gas",
        about: "dust, smoke, fire, blasts: runs a program, a .metal file of your own (`stoked steps header`, `stoked steps program`)",
        text: STEPS,
        head: "    Gas {",
    },
    Group {
        name: "header",
        about: "the JSON header at the top of a gas program",
        text: GAS,
        head: "pub struct Header {",
    },
    Group {
        name: "water",
        about: "water with depth, pools, waves, spray: runs a program (`stoked steps waterheader`)",
        text: STEPS,
        head: "    Water {",
    },
    Group {
        name: "waterheader",
        about: "the JSON header at the top of a water program",
        text: WATER,
        head: "pub struct Header {",
    },
    Group {
        name: "sheet",
        about: "thin water over ground: floods, runoff, puddles",
        text: SHEET,
        head: "pub struct Flood {",
    },
    Group {
        name: "grains",
        about: "sand, soil, mud, snow: closed objects turned into grains",
        text: GRAINS,
        head: "pub struct Heap {",
    },
    Group { name: "source", about: "one of `from` of a grains step", text: GRAINS, head: "pub struct Source {" },
    Group {
        name: "matter",
        about: "what `is` of a source may change, after `like`: {\"like\": \"soil\", \"bond\": 500}",
        text: MATTER,
        head: "pub struct Matter {",
    },
    Group { name: "cloth", about: "cloth, rope and soft solids", text: SOFT, head: "pub struct Cloth {" },
    Group {
        name: "material",
        about: "one of `of` of a cloth step; what is left out comes from the material named in `like`",
        text: SOFT,
        head: "pub struct Material {",
    },
    Group { name: "hold", about: "one of `hold` of a cloth step", text: SOFT, head: "pub struct Hold {" },
    Group { name: "wind", about: "`wind` of a cloth step", text: SOFT, head: "pub struct Wind {" },
    Group {
        name: "program",
        about: "what a gas or water program sees and the functions it may use",
        text: "",
        head: "",
    },
    Group { name: "names", about: "ready-made materials for cloth and grains", text: "", head: "" },
];

/// group.setting, unit, range, and its meaning where the source has none of its own. An empty text: nothing to add.
const MORE: &[[&str; 4]] = &[
    ["shot.scene", "", "", ""],
    ["shot.look", "", "", "How the picture is developed: `stoked steps look`"],
    [
        "shot.steps",
        "",
        "",
        "The steps by names of your own: {\"dust\": {\"do\": \"gas\", ...}}. Whatever their order here, fracture steps run first, then rigid, water, grains, cloth, and gas last",
    ],
    [
        "look.exposure",
        "times",
        "above 0",
        "How open the camera is: a number, or [[frame, value], ...] with straight lines between. 2 is one stop brighter",
    ],
    ["look.glare", "times", "0 to 3", ""],
    ["look.haze", "times", "0 to 6", "Veil of light over the whole picture, 1 for a clean lens"],
    ["look.film", "", "0 to 1", "Softness and grain of a film print"],
    ["look.white", "share", "0 to 1 for red, green, blue", "Color the brightest light burns out to on this film"],
    ["look.black", "share", "0 to 1 for red, green, blue", ""],
    ["look.glare_color", "times", "red, green, blue", ""],
    [
        "look.color_edges",
        "",
        "0 to 3",
        "Green and pink edges on thin bright lines, as cameras that sharpen color have them; 1.5 is like a video camera",
    ],
    ["look.shutter", "frames", "0 to 1", ""],
    ["look.slow", "times", "1 to 1000", ""],
    ["fracture.of", "", "", "Object paths; `*` at the end stands for anything. Closed, convex, not animated"],
    ["fracture.size", "m", "above 0", "About how wide pieces are. Half the size is eight times the pieces"],
    ["fracture.seed", "", "any", "Another number cuts otherwise"],
    ["fracture.uneven", "", "0 to 1", ""],
    ["fracture.inside", "times", "red, green, blue", ""],
    ["fracture.rough", "m", "0 to 0.3", ""],
    ["rigid.pieces", "", "", "Name of the fracture step whose pieces these are"],
    [
        "rigid.on",
        "",
        "",
        "Convex objects that never move, such as the ground; what touches them at the start is glued to them",
    ],
    ["rigid.density", "kg/m3", "above 0", "Weight of the pieces: concrete 2400, brick 1900, wood 600"],
    ["rigid.strength", "Pa", "above 0", "Pull a bond survives; concrete 2e6 to 4e6, masonry about 5e5"],
    ["rigid.shear", "Pa", "above 0", "Shear a bond survives; about 1.5 times `strength`"],
    ["rigid.press", "Pa", "above 0", ""],
    ["rigid.spread", "share", "0 to 1", "How much bonds differ in strength, either way"],
    ["rigid.toughness", "s", "0 or more", ""],
    ["rigid.friction", "", "0 to 1", "How much pieces rub on each other and the ground"],
    ["rigid.crush", "Pa", "above 0", ""],
    [
        "rigid.steps",
        "per frame",
        "1 to 64",
        "Steps of the simulation. More is stiffer and slower; try 8 or 16 when things sink into each other or towers sway",
    ],
    ["rigid.rounds", "per step", "1 to 64", "Rounds of solving in each step"],
    ["rigid.stronger", "times", "above 0", ""],
    ["rigid.dusty", "times", "0 or more", ""],
    ["rigid.steel", "share", "0 to 1", ""],
    ["rigid.stretch", "m", "above 0", ""],
    ["rigid.hard", "J/kg", "0 or more", ""],
    ["rigid.rubble", "pieces", "0 or more", ""],
    ["rigid.charges", "", "", "What goes off, when and where: `stoked steps charge`"],
    ["rigid.tear", "share", "above 0", ""],
    ["rigid.densities", "kg/m3", "above 0", ""],
    ["rigid.exchanges", "per frame", "1 to 32", ""],
    ["charge.frame", "frame", "after the first", "When it goes off"],
    [
        "charge.min",
        "m",
        "",
        "Lower corner of its box: where the pieces stood at the start, however far they have moved since. A piece belongs to it if its middle lies inside",
    ],
    ["charge.max", "m", "", "Upper corner of its box"],
    ["charge.push", "m/s", "0 or more", "How fast the pieces in the box are thrown"],
    ["charge.from", "m", "", ""],
    [
        "charge.crush",
        "",
        "",
        "Turn the pieces in the box to grit and dust instead of throwing them, as real charges do with concrete columns",
    ],
    ["charge.dust", "share", "0 to 1", ""],
    ["charge.gas", "m3", "0 or more", ""],
    ["charge.lasts", "s", "above 0", ""],
    ["joint.between", "", "", "Two object paths"],
    ["joint.times", "times", "0 or more", ""],
    ["joint.steel", "share", "0 to 1", ""],
    ["debris.most", "pieces", "0 or more", ""],
    ["debris.size", "m", "above 0", ""],
    ["debris.deep", "m", "0 or more", ""],
    ["debris.gap", "m", "above 0", ""],
    ["gas.program", "", "", "The .metal file, beside the shot"],
    ["gas.controls", "", "", ""],
    ["water.program", "", "", "The .metal file, beside the shot"],
    ["header.frames", "frame", "", ""],
    ["header.bits", "specks", "0 to 5000000", ""],
    ["header.falling", "specks", "0 to 5000000", ""],
    ["header.load", "m3", "above 0", ""],
    ["header.min", "m", "", ""],
    ["header.size", "m", "above 0", "Size of that box. No larger than the effect gets: time and memory grow with it"],
    [
        "header.cell",
        "m",
        "above 0",
        "Width of a smoke cell; motion is solved `ratio` times coarser. One cell for one or two pixels of the final picture. Half the cell is eight times the work and more",
    ],
    ["header.ratio", "", "1 to 8", "How many times coarser motion is solved than smoke; 4 with `churn`"],
    ["header.steps", "per frame", "1 to 64", ""],
    ["header.curl", "", "0 to 4", "Keeps rolling motion alive"],
    [
        "header.wisps",
        "",
        "0 to 2",
        "Small swirls added to the fine smoke. `churn` does it better for clouds that live more than a few seconds",
    ],
    ["header.mix", "", "0 to 2", ""],
    ["header.carry", "", "exact or old", ""],
    [
        "header.calms",
        "s",
        "0 or more",
        "Smoke grows old: seconds in which its small swirls die down; 0 is off. Makes `g.age` known to the program",
    ],
    [
        "header.spread",
        "m/s",
        "0 or more",
        "How fast lumps of old smoke widen and blend; 0 is off. Makes `g.age` known to the program",
    ],
    ["header.billows", "", "0 to 3", ""],
    [
        "header.billow_size",
        "m",
        "4.5 cells of motion or more",
        "The largest of the billows; a quarter to a third of the cloud's height looks right",
    ],
    ["header.churn", "", "0 to 3", ""],
    ["header.dusty", "", "0 to 3", ""],
    [
        "header.smoke_color",
        "share",
        "0 to 1 for red, green, blue",
        "What a thick cloud of it looks like in white light: soot 0.05 to 0.2, building dust 0.6 to 0.8, steam and snow 0.92 to 0.97",
    ],
    [
        "header.forward",
        "",
        "-1 to 1",
        "How much of the light goes on forward: smoke glows around the edge with the sun behind it",
    ],
    ["header.glare", "times", "0 to 3", ""],
    ["header.haze", "times", "0 to 6", ""],
    ["header.glare_color", "times", "red, green, blue", ""],
    ["header.color_edges", "", "0 to 3", "Green and pink edges on thin bright lines"],
    ["header.white", "share", "0 to 1 for red, green, blue", ""],
    ["header.black", "share", "0 to 1 for red, green, blue", ""],
    ["header.film", "", "0 to 1", ""],
    ["header.controls", "", "", ""],
    ["waterheader.min", "m", "", ""],
    ["waterheader.size", "m", "above 0", "Size of that box"],
    ["waterheader.open", "", "", "Sides water may leave through: -x +x -y +y -z +z"],
    ["waterheader.cell", "m", "above 0", ""],
    ["waterheader.detail", "times", "1 to 4", ""],
    ["waterheader.inflows", "m/s", "", ""],
    ["waterheader.lively", "", "0 to 1", ""],
    ["waterheader.density", "kg/m3", "above 0", ""],
    ["waterheader.spray", "", "0 to 5", "Loose drops and foam on top of the water; 0 for none"],
    ["waterheader.foam", "s", "above 0", "How long foam lasts"],
    ["waterheader.bubbles", "", "0 or more", "How hard bubbles rise"],
    [
        "waterheader.grains",
        "grains",
        "0 or more",
        "The most drops, bubbles and flecks of foam at once; 2 million if left out",
    ],
    ["waterheader.aerate", "", "0 to 1", "How readily rushing water turns white"],
    [
        "waterheader.pays",
        "",
        "0 to 1",
        "Share of the lift from evening out crowded water that fast water pays from its speed; above 0 only for a closed tank that sloshes for more than half a minute",
    ],
    ["waterheader.arrives", "", "0 to 1", "How white it already is when it comes out of a source"],
    ["waterheader.froth", "m", "above 0", "Size of the lumps of froth; four cells if left out"],
    ["waterheader.relief", "", "0 to 1", "How deep the lumps of froth are"],
    ["waterheader.renew", "s", "above 0", ""],
    ["waterheader.whiteness", "", "0 to 1", "How white floating foam looks"],
    [
        "waterheader.rests",
        "s",
        "0 or more",
        "How long thick foam rests on quiet water, as in a pool; 0: no longer than `foam`",
    ],
    [
        "waterheader.wet",
        "share",
        "0 to 1 for red, green, blue",
        "Share of its light that ground keeps where water touched it; left out, nothing gets wet",
    ],
    ["waterheader.dries", "s", "above 0", "How long wet ground takes to dry"],
    ["waterheader.mist", "", "0 to 1", "How thick the finest spray hangs in the air"],
    ["waterheader.drop", "m", "above 0", "Radius of a drop"],
    ["waterheader.clear", "m", "above 0, for red, green, blue", "Depth at which light falls to a third"],
    ["waterheader.murk", "share", "0 to 1 for red, green, blue", "Color of deep water"],
    ["waterheader.controls", "", "", ""],
    ["sheet.on", "", "", ""],
    ["sheet.min", "m", "", "Least corner of the area, along x and y"],
    ["sheet.size", "m", "above 0", "Size of the area along x and y. Water that leaves it is gone"],
    ["sheet.cell", "m", "above 0", "Width of a cell. Waves need some eight cells"],
    ["sheet.drawn", "m", "", ""],
    ["sheet.inflows", "m/s", "", ""],
    ["sheet.early", "s", "0 or more", ""],
    ["sheet.rough", "", "above 0", ""],
    ["sheet.rougher", "", "above 0", "`rough` of some objects, by path"],
    ["sheet.clings", "m", "0 or more", ""],
    ["sheet.aerate", "", "0 or more", "How readily churning water turns white"],
    ["sheet.bubbles", "m/s", "0 or more", "How fast the air rises out of it"],
    ["sheet.foam", "s", "0 or more", "How long foam floats"],
    ["sheet.whiteness", "", "0 to 1", "How white churned water and foam look"],
    ["sheet.stir", "", "0 or more", "Strength of the eddies the ground stirs up"],
    ["sheet.eddy", "m", "above 0", "The widest of these eddies"],
    ["sheet.renew", "s", "above 0", "How long one lasts"],
    ["sheet.clumps", "", "0 or more", ""],
    ["sheet.gusts", "", "0 to 2", ""],
    ["sheet.gust", "m", "0 or more", ""],
    ["sheet.skin", "", "above 0", ""],
    ["sheet.rim", "", "0 to 1", ""],
    ["sheet.mixes", "", "0 or more", "How strongly turbulence evens out speeds side by side"],
    [
        "sheet.uneven",
        "",
        "above 0",
        "How much faster water runs on top than at the bed, against the usual profile. More means lower, denser roll waves; less, a few big surges",
    ],
    ["sheet.seed", "", "any", "Another number gives other eddies"],
    ["sheet.shutter", "frames", "0 to 1", ""],
    ["sheet.clear", "m", "above 0, for red, green, blue", "Depth at which light falls to a third"],
    ["sheet.murk", "share", "0 to 1 for red, green, blue", "Color of deep water in white light"],
    ["sheet.wet", "share", "0 to 1 for red, green, blue", "Share of its light the ground keeps when wet"],
    ["sheet.floats", "kg/m2", "above 0", ""],
    ["grains.from", "", "", "Where grains come from, by names of your own: `stoked steps source`"],
    ["grains.cell", "m", "above 0", ""],
    ["grains.min", "m", "", ""],
    ["grains.size", "m", "", "Size of that box"],
    ["grains.grip", "", "0 to 1", ""],
    ["grains.holds", "share", "0 to 1", ""],
    ["grains.slip", "", "0 to `grip`", ""],
    ["grains.load", "Pa", "0 to 1e8", ""],
    ["grains.sound", "m/s", "above 0", ""],
    ["grains.controls", "", "", "Values the program sees as P.name"],
    ["grains.dust", "", "0 or more", ""],
    ["grains.powder", "", "0 or more", ""],
    ["source.speed", "m/s", "", ""],
    ["source.pour", "frame", "", ""],
    ["source.color", "share", "0 to 1 for red, green, blue", ""],
    ["source.inside", "share", "0 to 1 for red, green, blue", ""],
    ["source.crust", "m", "0 or more", "How deep the dry crust goes"],
    ["source.wears", "shear", "above 0, to 1", "Tumbled this far, the dry skin is off; needs `inside`"],
    ["source.dry", "share", "0 to 1", ""],
    ["source.soft", "m", "0 or more", ""],
    ["source.crisp", "times", "above 0", ""],
    ["matter.density", "kg/m3", "above 0", ""],
    ["matter.solid", "kg/m3", "above 0", ""],
    ["matter.angle", "degrees", "0 to 80", ""],
    ["matter.flowing", "degrees", "0 to 80", "That angle once it flows"],
    ["matter.bond", "Pa", "0 or more", ""],
    ["matter.brittle", "strain", "above 0", ""],
    ["matter.uneven", "", "0 to 1", "How unevenly bonds are spread"],
    ["matter.lump", "m", "above 0", "Width of the lumps in which bonds differ"],
    ["matter.blocks", "m", "0 to 100", ""],
    ["matter.cap", "Pa", "0 or more", ""],
    ["matter.harden", "", "0 or more", "How fast crushing hardens it"],
    ["matter.stick", "", "0 or more", "How much crushing mends its bonds"],
    ["matter.thick", "Pa s", "0 or more", ""],
    ["matter.drag", "times", "0 or more", ""],
    ["matter.spread", "", "0 to 1", ""],
    ["matter.grain", "m", "above 0", ""],
    ["matter.fine", "m", "0 to `grain`", "Width of the finest grains; 0: all alike"],
    ["matter.cling", "Pa", "0 or more", ""],
    ["matter.settle", "", "0 to 1", ""],
    ["matter.pieces", "share", "0 to 1", ""],
    ["matter.toss", "times", "0 or more", "How fast those pieces fly, against the speed at which it is torn"],
    ["matter.flat", "", "0 to 0.95", ""],
    ["matter.packs", "", "0 to 10", ""],
    ["cloth.hold", "", "", "Points that are held: `stoked steps hold`"],
    ["cloth.wind", "", "", "`stoked steps wind`"],
    ["cloth.sew", "m", "0 or more", ""],
    ["cloth.friction", "", "0 to 1", "How much it rubs on what it touches"],
    [
        "cloth.grips",
        "",
        "true or false",
        "What friction can hold stays where it lies. With `false` it creeps on, as cloth did before this was the rule",
    ],
    ["cloth.before", "frames", "0 or more", ""],
    ["cloth.steps", "per frame", "1 or more", ""],
    ["cloth.newton", "per step", "1 or more", "Corrections in each step"],
    ["cloth.rounds", "per correction", "1 or more", "Rounds of solving in each correction"],
    ["material.like", "", "", "A ready-made material: `stoked steps names`"],
    ["material.kind", "", "cloth, rope or solid", "What it is, if `like` is left out"],
    ["material.weight", "kg/m2, kg/m, kg/m3", "above 0", "Of cloth, rope, solid"],
    [
        "material.stretch",
        "N/m, N, Pa",
        "above 0",
        "Force to double its length: of cloth a meter wide, of rope, of a solid (Young's modulus)",
    ],
    ["material.poisson", "", "0 to 0.499", "How much it narrows as it stretches"],
    ["material.bend", "N m, N m2", "0 or more", "How hard it is to bend: cloth, rope"],
    [
        "material.sets",
        "m",
        "0 or more",
        "Radius below which a fold, or a bend of rope, stays: it springs back only by what this radius would. 0: always springs back",
    ],
    ["material.sets_in", "s", "0 or more", "Time it takes to set; 0 at once"],
    ["material.thickness", "m", "above 0", "How near other things come"],
    ["material.damp", "s", "0 or more", "Time over which its own friction eats stretching"],
    ["material.damp_bend", "s", "0 or more", "The same for bending"],
    ["material.drag", "", "0 or more", "Push of the wind square on"],
    ["material.skin", "", "0 or more", "Push of the wind along the surface"],
    [
        "material.tear",
        "share",
        "above 0",
        "Stretch at which it parts: 0.3 is 30 percent. Never, if left out. Not for solids",
    ],
    ["material.porous", "share", "0 to 1", ""],
    ["material.hem", "m", "0 or more", ""],
    ["material.crease", "m", "0 or more", ""],
    ["material.size", "m", "above 0", ""],
    ["material.velocity", "m/s", "", ""],
    ["hold.near", "m", "", "A place, as the scene stands in its first frame"],
    ["hold.within", "m", "above 0", "Every point this near is held"],
    ["hold.until", "frame", "", ""],
    ["wind.speed", "m/s", "", ""],
    ["wind.gust", "share", "0 to 1", ""],
    ["wind.size", "m", "above 0", "How wide the swirls of the gusts are"],
    ["wind.cling", "", "0 to 0.3", ""],
];

struct Setting {
    name: String,
    kind: String,
    /// None: it must be given.
    default: Option<String>,
    about: String,
}

/// The end of what opens at `from`, one past its closing bracket. Comments do not count.
fn closing(s: &str, from: usize) -> usize {
    let (b, mut depth, mut i) = (s.as_bytes(), 0, from);
    while i < b.len() {
        if b[i..].starts_with(b"//") {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        match b[i] {
            b'{' | b'[' | b'(' => depth += 1,
            b'}' | b']' | b')' => {
                depth -= 1;
                if depth == 0 {
                    return i + 1;
                }
            }
            _ => {}
        }
        i += 1;
    }
    s.len()
}
/// What a function without arguments gives back, as its source says it: `fn grip() -> f64 { 0.6 }`.
fn gives(text: &str, name: &str) -> String {
    let Some(at) = text.find(&format!("fn {name}() ->")) else { return "?".into() };
    let open = at + text[at..].find('{').unwrap_or(0);
    let body = text[open + 1..closing(text, open) - 1].trim();
    // Some take theirs from the solver's own.
    if let Some(field) = body.strip_prefix("Settings::default().") {
        return SHALLOW
            .split("impl Default for Settings")
            .nth(1)
            .and_then(|s| s.split(&format!(" {field}: ")).nth(1))
            .and_then(|s| s.split([',', ' ']).next())
            .unwrap_or("?")
            .into();
    }
    match body.strip_prefix('[').and_then(|b| b.strip_suffix("; 3]")) {
        Some(x) => format!("[{x}, {x}, {x}]"),
        None => body.into(),
    }
}
/// The fields of a struct, or of one kind of an enum, with the comments that belong to each.
fn fields(text: &str, head: &str) -> Vec<Setting> {
    let Some(at) = text.find(head).filter(|_| !head.is_empty()) else { return vec![] };
    let open = at + head.len() - 1;
    let mut rest = &text[open + 1..closing(text, open) - 1];
    let (mut out, mut about, mut marks): (Vec<Setting>, Vec<&str>, String) = Default::default();
    loop {
        rest = rest.trim_start_matches(|c: char| c.is_whitespace() || c == ',');
        if rest.is_empty() {
            break;
        }
        if rest.starts_with("//") {
            let end = rest.find('\n').unwrap_or(rest.len());
            if let Some(t) = rest[..end].strip_prefix("///") {
                about.push(t.trim());
            }
            rest = &rest[end..];
        } else if rest.starts_with("#[") {
            let end = closing(rest, 1);
            marks += &rest[..end];
            rest = &rest[end..];
        } else {
            let Some((name, tail)) = rest.split_once(':') else { break };
            let (mut depth, mut end) = (0, tail.len());
            for (i, c) in tail.char_indices() {
                match c {
                    '<' | '[' | '(' => depth += 1,
                    '>' | ']' | ')' => depth -= 1,
                    ',' if depth == 0 => {
                        end = i;
                        break;
                    }
                    _ => {}
                }
            }
            let (name, kind) = (
                name.trim().trim_start_matches("pub(crate) ").trim_start_matches("pub ").to_string(),
                tail[..end].trim().to_string(),
            );
            let default = if let Some(f) = marks.split("default = \"").nth(1).and_then(|x| x.split('"').next()) {
                Some(gives(text, f))
            } else if marks.contains("default") || kind.starts_with("Option") {
                Some(match kind.as_str() {
                    "f64" | "usize" | "u64" => "0".into(),
                    "bool" => "false".into(),
                    "DVec3" | "[f64; 3]" => "[0, 0, 0]".into(),
                    "Exposure" => "1".into(),
                    "Carry" => "exact".into(),
                    _ => "none".into(),
                })
            } else {
                None
            };
            if !marks.contains("skip") {
                out.push(Setting { name, kind, default, about: about.join(" ") });
            }
            about.clear();
            marks.clear();
            rest = &tail[end..];
        }
    }
    out
}
fn group(name: &str) -> Option<&'static Group> {
    GROUPS.iter().find(|g| g.name == name)
}
fn more(group: &str, setting: &str) -> Option<&'static [&'static str; 4]> {
    MORE.iter().find(|m| m[0].split_once('.') == Some((group, setting)))
}
/// Rust's words for a kind, in those of JSON.
fn plain(kind: &str) -> String {
    let k = kind.strip_prefix("Option<").and_then(|k| k.strip_suffix('>')).unwrap_or(kind);
    match k {
        "f64" => "number",
        "usize" | "u64" | "i32" => "whole number",
        "bool" => "true or false",
        "String" => "text",
        "Vec<String>" => "list of paths",
        "DVec3" | "[f64; 3]" => "[x, y, z]",
        "DVec2" => "[x, y]",
        "[DVec2; 2]" => "[[x, y], [x, y]]",
        "Carry" => "text",
        "u32" => "whole number",
        "[f64; 2]" | "[i32; 2]" => "[from, to]",
        "[bool; 6]" => "six of true or false",
        "[String; 2]" => "two paths",
        "BTreeMap<String, f64>" => "{name: number}",
        "BTreeMap<String, String>" => "{name: path}",
        "BTreeMap<String, DVec3>" => "{path: [x, y, z]}",
        "BTreeMap<String, DVec2>" => "{path: [x, y]}",
        "Exposure" => "number or keys",
        _ if k.starts_with("Vec<") => "list",
        _ if k.starts_with("BTreeMap<") => "by name",
        _ => "group",
    }
    .into()
}
fn row(out: &mut String, g: &Group, s: &Setting) {
    let m = more(g.name, &s.name).copied().unwrap_or(["", "", "", ""]);
    let mut facts = vec![plain(&s.kind)];
    if !m[1].is_empty() {
        facts.push(m[1].into());
    }
    if !m[2].is_empty() {
        facts.push(m[2].into());
    }
    facts.push(match &s.default {
        None => "NEEDED".into(),
        Some(d) if d == "none" => "may be left out".into(),
        Some(d) => format!("default {d}"),
    });
    let _ =
        writeln!(out, "  {}  ({})\n      {}", s.name, facts.join("; "), if m[3].is_empty() { &s.about } else { m[3] });
}
fn page(g: &Group) -> String {
    if g.name == "program" {
        return format!(
            "{}\n\nThese stand in sim/src/program_head.metal and program_tools.metal. A gas program defines react, push and look, shed and fly if it asks for `bits`, and lose if it asks for `falling`.\n",
            PROGRAM.join("\n")
        );
    }
    if g.name == "names" {
        let cloth: std::collections::BTreeMap<String, serde_json::Value> =
            serde_json::from_str(include_str!("../../rigs/src/materials.json")).expect("materials.json");
        return format!(
            "For `like` in a cloth step:\n{}\nFor `is` in a grains step:\n  {}\n",
            cloth.iter().map(|(k, v)| format!("  {k:<14}{v}")).collect::<Vec<_>>().join("\n"),
            stoked_sim_names()
        );
    }
    let mut out = format!("{}: {}\n", g.name, g.about);
    for s in fields(g.text, g.head) {
        row(&mut out, g, &s);
    }
    out
}
fn stoked_sim_names() -> String {
    stoked_rigs::GRAIN_MATERIALS.join(", ")
}

/// All groups, one group, or whatever setting has that name.
pub fn told(name: Option<&str>) -> Result<String, Vec<Diagnostic>> {
    let Some(name) = name else {
        let mut out = String::from(
            "A shot is a JSON file with a set, a look, and steps. Each step says what it does with `do`: fracture, rigid, cloth, grains, gas, water, sheet.\n\n",
        );
        for g in &GROUPS {
            let _ = writeln!(out, "  {:<12}{}", g.name, g.about);
        }
        out += "\n`stoked steps NAME` lists the settings of one of these; `stoked steps strength` finds a setting by its name.\n";
        return Ok(out);
    };
    if let Some(g) = group(name) {
        return Ok(page(g));
    }
    let bare = name.rsplit('.').next().unwrap_or(name);
    let mut out = String::new();
    let mut all: Vec<String> = GROUPS.iter().map(|g| g.name.to_string()).collect();
    for g in &GROUPS {
        for s in fields(g.text, g.head) {
            if s.name == bare && (bare == name || name.starts_with(g.name)) {
                let _ = writeln!(out, "{}:", g.name);
                row(&mut out, g, &s);
            }
            all.push(s.name);
        }
    }
    if !out.is_empty() {
        return Ok(out);
    }
    Err(vec![
        Diagnostic::error(
            "UNKNOWN_SETTING",
            name,
            format!("no step and no setting has this name{}", perhaps(name, all.iter().map(|s| s.as_str()))),
        )
        .with(GROUPS.iter().map(|g| g.name)),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    /// A setting that is new in the engine must be explained here before this is green again, and one that is gone must
    /// go here too.
    #[test]
    fn every_setting_is_told() {
        let mut wrong = vec![];
        for g in GROUPS.iter().filter(|g| !g.head.is_empty()) {
            let all = fields(g.text, g.head);
            if all.is_empty() {
                wrong.push(format!("{}: nothing found in the source at `{}`", g.name, g.head));
            }
            for s in &all {
                let m = more(g.name, &s.name);
                if s.about.is_empty() && m.is_none_or(|m| m[3].is_empty()) {
                    wrong.push(format!("{}.{} has no meaning", g.name, s.name));
                }
                let counts = ["f64", "i32", "usize", "DVec3", "DVec2"].iter().any(|k| s.kind.contains(k));
                if counts && m.is_none() {
                    wrong.push(format!("{}.{} ({}) has no unit and range in MORE", g.name, s.name, s.kind));
                }
                if s.default.as_deref() == Some("?") {
                    wrong.push(format!("{}.{}: its default was not found", g.name, s.name));
                }
            }
            for m in MORE.iter().filter(|m| m[0].split_once('.').unwrap().0 == g.name) {
                if !all.iter().any(|s| m[0].ends_with(&format!(".{}", s.name))) {
                    wrong.push(format!("{} is in MORE, not in the source", m[0]));
                }
            }
        }
        for m in MORE {
            if group(m[0].split_once('.').unwrap().0).is_none() {
                wrong.push(format!("{}: no such group", m[0]));
            }
        }
        assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
    }
    #[test]
    fn defaults_are_those_of_the_source() {
        let all = fields(STEPS, "    Rigid {");
        let of = |n: &str| all.iter().find(|s| s.name == n).unwrap().default.clone();
        assert_eq!(
            (of("strength"), of("friction"), of("rubble"), of("press"), of("hard")),
            (None, Some("0.6".into()), Some("6000".into()), Some("none".into()), Some("0".into()))
        );
        assert_eq!(
            fields(SHEET, "pub struct Flood {").iter().find(|s| s.name == "clings").unwrap().default.as_deref(),
            Some("0.003")
        );
        assert_eq!(
            fields(STEPS, "    Fracture {").iter().find(|s| s.name == "inside").unwrap().default.as_deref(),
            Some("[1.0, 1.0, 1.0]")
        );
    }
    #[test]
    fn a_mistyped_name_is_answered() {
        assert!(told(Some("strenght")).unwrap_err()[0].message.contains("`strength`"));
        assert!(told(Some("rigid.friction")).unwrap().starts_with("rigid:"));
    }
}
