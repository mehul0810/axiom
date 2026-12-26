"""Small, paired English word problems for the Nano 2.8 numerical curriculum.

The letters in a program refer to semantic roles. They become mention indices
only after the sentences have been put in their final order.
"""

from random import Random
from typing import NamedTuple


class Detail(NamedTuple):
    statements: tuple
    questions: tuple


class Problem(NamedTuple):
    details: tuple
    questions: tuple
    program: str


def _detail(first, second, direct, alternate):
    return Detail((first, second), (direct, alternate))


def _initial(text):
    return text[0].upper() + text[1:]


def _stock(place, items, where):
    return _detail(
        f"{_initial(place)} holds {{n}} {items}.",
        f"There are {{n}} {items} {where}.",
        f"How many {items} are {where}?",
        f"How many {items} does {place} hold?",
    )


def _extra(place, items):
    location = {"the farm": "on", "the craft fair": "at"}.get(place, "in")
    return _detail(
        f"{_initial(place)} has {{n}} {items}.",
        f"There are {{n}} {items} {location} {place}.",
        f"How many {items} does {place} have?",
        f"How many {items} are there {location} {place}?",
    )


def _compare(items, first, second, both):
    a, b = first[1], second[1]
    details = (_stock(first[0], items, a), _stock(second[0], items, b))
    return (
        Problem(details, (
            f"How many {items} are {a} and {b} combined?",
            f"What is the total number of {items} {both}?",
        ), "ab+"),
        Problem(details, (
            f"How many more {items} are {a} than {b}?",
            f"What is the difference between the counts of {items} {a} and {b}?",
        ), "ab-"),
    )


def _balance(place, items, incoming=None, outgoing=None):
    """Infer either end of the day from the other end and all stock changes."""
    def movement(verb, verb_base, qualifier=""):
        return _detail(
            f"During the day, {place} {verb} {{n}} {items}{qualifier}.",
            f"{_initial(place)} {verb} {{n}} {items} between opening and closing{qualifier}.",
            f"How many {items} did {place} {verb_base} during the day?",
            f"How many {items} did {place} {verb_base} between opening and closing?",
        )

    changes = []
    for action in (incoming, outgoing):
        if action:
            changes.append(movement(*action))

    def direction(known, ask, program):
        count = _detail(
            f"At {known}, {place} had {{n}} {items} in stock.",
            f"{_initial(place)} had {{n}} {items} on hand at {known} time.",
            f"How many {items} did {place} have at {known}?",
            f"How many {items} were in stock at {known} time?",
        )
        return Problem((count, *changes), (
            f"How many {items} did {place} have at {ask}?",
            f"How many {items} were in stock at {ask} time?",
        ), program)

    if incoming and outgoing:
        return direction("opening", "closing", "ab+c-"), direction("closing", "opening", "ab-c+")
    if incoming:
        return direction("opening", "closing", "ab+"), direction("closing", "opening", "ab-")
    return direction("closing", "opening", "ab+"), direction("opening", "closing", "ab-")


def _containers(who, verb, plural):
    past, base = verb
    return _detail(
        f"{_initial(who)} {past} {{n}} {plural}.",
        f"In all, {who} {past} {{n}} {plural}.",
        f"How many {plural} did {who} {base}?",
        f"What was the total number of {plural} {who} {past}?",
    )


def _units(items, single):
    return _detail(
        f"Each {single} contains {{n}} {items}.",
        f"There are {{n}} {items} in every {single}.",
        f"How many {items} are in each {single}?",
        f"How many {items} does a single {single} contain?",
    )


def _shared(items, plural):
    return _detail(
        f"{{n}} {items} are divided evenly among the {plural}.",
        f"The {plural} contain {{n}} {items} in all, with equal numbers in each.",
        f"How many {items} are there across all the {plural}?",
        f"How many {items} were divided equally among the {plural}?",
    )


def _packs(who, verb, single, plural, items):
    count = _containers(who, verb, plural)
    return (
        Problem((count, _units(items, single)), (
            f"How many {items} are in all the {plural} together?",
            f"What is the total number of {items} across the {plural}?",
        ), "ab*"),
        Problem((count, _shared(items, plural)), (
            f"How many {items} are in each {single}?",
            f"How many {items} does a single {single} contain?",
        ), "ba/"),
    )


def _work(who, past, base, items, time, times):
    duration = _detail(
        f"{_initial(who)} worked for {{n}} {times}.",
        f"The job took {who} {{n}} {times}.",
        f"How many {times} did {who} work?",
        f"How many {times} did the job take?",
    )
    rate = _detail(
        f"{_initial(who)} {past} {{n}} {items} per {time}.",
        f"Each {time}, {who} {past} {{n}} {items}.",
        f"How many {items} did {who} {base} per {time}?",
        f"How many {items} did {who} {base} each {time}?",
    )
    total = _detail(
        f"{_initial(who)} {past} {{n}} {items} in all, at a steady rate.",
        f"Working at a constant pace, {who} {past} {{n}} {items} in total.",
        f"How many {items} did {who} {base} in all?",
        f"How many {items} did {who} {base} over the whole job?",
    )
    return (
        Problem((duration, rate), total.questions, "ab*"),
        Problem((duration, total), rate.questions, "ba/"),
    )


def _side(per_group, who, verb, single, plural, items, other, where):
    count = _containers(who, verb, plural)
    if per_group:
        detail = _shared(items, plural)
        main = f"a single {single}"
        program = "ba/"
    else:
        detail = _units(items, single)
        main = f"the {plural}"
        program = "ab*"
    details = (count, detail, _stock(other, items, where))
    return (
        Problem(details, (
            f"How many {items} are there in total if we count those in {main} and those {where}?",
            f"What is the combined count of {items} in {main} and {where}?",
        ), program + "c+"),
        Problem(details, (
            f"How many more {items} are in {main} than {where}?",
            f"By how many does the count of {items} in {main} exceed the count {where}?",
        ), program + "c-"),
    )


def _mix(per_group, who, verb, single, plural, items, first, second):
    def kind(adjective):
        name = f"{adjective} {items}"
        return _shared(name, plural) if per_group else _units(name, single)

    details = (kind(first), kind(second), _containers(who, verb, plural))
    scope, end = (f"in each {single}", "c/") if per_group else (f"across all the {plural}", "c*")
    return (
        Problem(details, (
            f"How many {items} of both kinds are there {scope}?",
            f"What is the combined number of {first} and {second} {items} {scope}?",
        ), "ab+" + end),
        Problem(details, (
            f"How many more {first} {items} than {second} {items} are there {scope}?",
            f"By how many do {first} {items} outnumber {second} {items} {scope}?",
        ), "ab-" + end),
    )


def _scale(who, past, base, items, times):
    sample = _detail(
        f"In the trial, {who} {past} {{n}} {items}.",
        f"{_initial(who)} {past} {{n}} {items} during the trial.",
        f"How many {items} did {who} {base} in the trial?",
        f"How many {items} did {who} {base} during the trial?",
    )
    duration = _detail(
        f"The trial lasted {{n}} {times}.",
        f"The trial took {{n}} {times}.",
        f"How many {times} did the trial last?",
        f"How many {times} did the trial take?",
    )
    next_time = _detail(
        f"The next run will last {{n}} {times}.",
        f"{_initial(who)} will work for {{n}} {times} on the next run.",
        f"How many {times} will the next run last?",
        f"How many {times} are planned for the next run?",
    )
    next_count = _detail(
        f"The target for the next run is {{n}} {items}.",
        f"{_initial(who)} needs to {base} {{n}} {items} on the next run.",
        f"How many {items} are needed on the next run?",
        f"What is the target number of {items} for the next run?",
    )
    return (
        Problem((sample, duration, next_time), (
            f"At the same rate, how many {items} will {who} {base} on the next run?",
            f"How many {items} will {who} {base} on the next run if the pace stays the same?",
        ), "ab/c*"),
        Problem((sample, duration, next_count), (
            f"At the same rate, how many {times} will {who} need for the next run?",
            f"How many {times} will it take to hit the new target at the trial rate?",
        ), "bc*a/"),
    )


def _catalog():
    """Each family has a contrast and an optional, independently askable detail."""
    fill = ("filled", "fill")
    prepare = ("prepared", "prepare")
    make = ("made", "make")
    sell = ("sold", "sell")
    receive = ("received", "receive")

    # Compare collections seen in different parts of the same place.
    for family, place, other, items, left, right, both in (
        ("library_shelves", "the library", "reading lamps", "novels",
         ("the top shelf", "on the top shelf"), ("the bottom shelf", "on the bottom shelf"), "shelves"),
        ("orchard_crates", "the orchard", "ladders", "pears",
         ("the wooden crate", "in the wooden crate"), ("the plastic crate", "in the plastic crate"), "crates"),
        ("station_racks", "the station", "ticket machines", "bicycles",
         ("the east rack", "on the east rack"), ("the west rack", "on the west rack"), "racks"),
        ("market_baskets", "the market", "stalls", "lemons",
         ("the wicker basket", "in the wicker basket"), ("the wire basket", "in the wire basket"), "baskets"),
        ("classroom_jars", "the classroom", "desks", "marbles",
         ("the tall jar", "in the tall jar"), ("the short jar", "in the short jar"), "jars"),
        ("gallery_walls", "the gallery", "benches", "photographs",
         ("the north wall", "on the north wall"), ("the south wall", "on the south wall"), "walls"),
        ("costume_chests", "the theater", "mirrors", "scarves",
         ("the blue chest", "in the blue chest"), ("the black chest", "in the black chest"), "chests"),
        ("mail_bins", "the post office", "counters", "letters",
         ("the priority bin", "in the priority bin"), ("the regular bin", "in the regular bin"), "bins"),
    ):
        yield family, _extra(place, other), _compare(items, left, right, f"{left[1].split()[0]} both {both}")

    # Changes in either direction, including inferring an earlier count.
    for family, place, other, items, incoming, outgoing in (
        ("bakery_sales", "the bakery", "ovens", "loaves", None, sell),
        ("pool_rentals", "the pool shop", "lockers", "towels", None,
         ("rented out", "rent out", ", with no returns that day")),
        ("nursery_sales", "the plant nursery", "greenhouses", "rose bushes", None, sell),
        ("pantry_donations", "the food pantry", "volunteers", "meal kits", None, ("gave away", "give away")),
        ("bistro_delivery", "the bistro", "tables", "bottles of juice", receive, None),
        ("tailor_delivery", "the fabric store", "cutting mats", "rolls of cotton", receive, None),
        ("print_shop", "the print shop", "printers", "posters", ("printed", "print"), None),
        ("craft_shop", "the craft shop", "worktables", "candles", make, None),
        ("bookshop_flow", "the bookshop", "display stands", "atlases", receive, sell),
        ("cafe_flow", "the cafe", "bar stools", "sandwiches", prepare, sell),
        ("warehouse_flow", "the warehouse", "loading bays", "pallets", receive, ("shipped", "ship")),
        ("garden_flow", "the garden center", "carts", "seed packets", receive, ("handed out", "hand out")),
    ):
        yield family, _extra(place, other), _balance(place, items, incoming, outgoing)

    # Uniform groups and constant work rates.
    for family, place, other, who, verb, single, plural, items in (
        ("lunch_boxes", "the school", "serving carts", "the cook", fill, "lunch box", "lunch boxes", "grapes"),
        ("paint_sets", "the art studio", "easels", "the artist", prepare, "paint set", "paint sets", "paint tubes"),
        ("bead_pouches", "the craft fair", "vendors", "the jeweler", fill, "pouch", "pouches", "beads"),
        ("hiking_kits", "the trail center", "guides", "the ranger", prepare, "kit", "kits", "snack bars"),
        ("cupcake_trays", "the bakery", "mixers", "the baker", fill, "tray", "trays", "cupcakes"),
        ("concert_packets", "the venue", "entrances", "the promoter", prepare, "packet", "packets", "tickets"),
        ("seed_envelopes", "the farm", "tractors", "the farmer", fill, "envelope", "envelopes", "seeds"),
        ("quiz_rounds", "the club", "teams", "the host", prepare, "round", "rounds", "questions"),
        ("ball_tubs", "the gym", "courts", "the coach", fill, "tub", "tubs", "tennis balls"),
        ("supply_cases", "the workshop", "benches", "the technician", prepare, "case", "cases", "drill bits"),
    ):
        yield family, _extra(place, other), _packs(who, verb, single, plural, items)

    for family, place, other, who, past, base, items, unit in (
        ("editing", "the newsroom", "desks", "the editor", "checked", "check", "pages", "hour"),
        ("bicycle_repair", "the repair shop", "toolboxes", "the mechanic", "fixed", "fix", "bikes", "day"),
        ("labeling", "the factory", "loading docks", "the machine", "labeled", "label", "bottles", "minute"),
        ("sorting", "the depot", "trucks", "the clerk", "sorted", "sort", "parcels", "minute"),
        ("sewing", "the studio", "mannequins", "the tailor", "sewed", "sew", "aprons", "day"),
        ("tree_planting", "the park", "picnic areas", "the crew", "planted", "plant", "trees", "hour"),
    ):
        yield family, _extra(place, other), _work(who, past, base, items, unit, unit + "s")

    # Contrast a collection (or a share of it) with a separate supply.
    for family, share, place, other, who, verb, single, plural, items, side in (
        ("egg_cartons", False, "the farm", "barns", "the farmer", fill, "carton", "cartons", "eggs", "basket"),
        ("letter_bags", False, "the mailroom", "scales", "the courier", fill, "bag", "bags", "letters", "bin"),
        ("toy_boxes", False, "the playroom", "puzzles", "the teacher", fill, "box", "boxes", "blocks", "bucket"),
        ("soda_crates", False, "the kiosk", "price tags", "the vendor", fill, "crate", "crates", "cans", "fridge"),
        ("cookie_tins", False, "the cafe", "booths", "the chef", fill, "tin", "tins", "cookies", "jar"),
        ("screw_packs", False, "the hardware store", "aisles", "the clerk", prepare, "pack", "packs", "screws", "drawer"),
        ("apple_baskets", True, "the orchard", "wagons", "the picker", fill, "basket", "baskets", "apples", "bag"),
        ("eraser_cases", True, "the school", "classrooms", "the teacher", prepare, "case", "cases", "erasers", "drawer"),
        ("flower_vases", True, "the florist's shop", "shelves", "the florist", fill, "vase", "vases", "roses", "jug"),
        ("stamp_albums", True, "the museum", "guides", "the curator", prepare, "album", "albums", "stamps", "envelope"),
        ("candy_jars", True, "the sweet shop", "scoops", "the manager", fill, "jar", "jars", "mints", "bowl"),
        ("muffin_boxes", True, "the bakery", "ovens", "the baker", fill, "box", "boxes", "muffins", "basket"),
    ):
        yield family, _extra(place, other), _side(
            share, who, verb, single, plural, items, f"the {side}", f"in the {side}"
        )

    # Combine or compare two types, then scale across groups or divide evenly.
    for family, share, place, other, who, verb, single, plural, items, first, second in (
        ("flower_bundles", False, "the flower market", "stalls", "the florist", make,
         "bouquet", "bouquets", "tulips", "red", "yellow"),
        ("marker_sets", False, "the art room", "stools", "the teacher", prepare,
         "set", "sets", "markers", "thin", "thick"),
        ("fruit_bags", False, "the orchard", "ladders", "the grower", fill,
         "bag", "bags", "apples", "green", "red"),
        ("game_pouches", False, "the games club", "tables", "the host", fill,
         "pouch", "pouches", "tokens", "gold", "silver"),
        ("repair_kits", False, "the garage", "workbenches", "the mechanic", prepare,
         "kit", "kits", "bolts", "long", "short"),
        ("tea_boxes", False, "the tea shop", "kettles", "the owner", fill,
         "box", "boxes", "tea bags", "herbal", "black"),
        ("lunch_trays", True, "the cafeteria", "sinks", "the cook", prepare,
         "tray", "trays", "rolls", "wheat", "rye"),
        ("marble_bags", True, "the toy shop", "windows", "the clerk", fill,
         "bag", "bags", "marbles", "blue", "white"),
        ("button_tins", True, "the sewing room", "machines", "the tailor", fill,
         "tin", "tins", "buttons", "round", "square"),
        ("plant_trays", True, "the greenhouse", "fans", "the gardener", fill,
         "tray", "trays", "seedlings", "tomato", "pepper"),
        ("sticker_packs", True, "the studio", "printers", "the designer", prepare,
         "pack", "packs", "stickers", "glossy", "matte"),
        ("pen_cups", True, "the office", "meeting rooms", "the assistant", fill,
         "cup", "cups", "pens", "black", "blue"),
    ):
        yield family, _extra(place, other), _mix(share, who, verb, single, plural, items, first, second)

    for family, place, other, who, past, base, items, times in (
        ("scan_trial", "the archive", "cabinets", "the archivist", "scanned", "scan", "pages", "minutes"),
        ("packing_trial", "the warehouse", "forklifts", "the team", "packed", "pack", "crates", "hours"),
        ("weaving_trial", "the mill", "looms", "the loom operator", "wove", "weave", "meters of cloth", "hours"),
        ("canning_trial", "the cannery", "conveyors", "the line", "sealed", "seal", "cans", "seconds"),
    ):
        yield family, _extra(place, other), _scale(who, past, base, items, times)


def _quantities(program, rng):
    """Sample from the physical situation so a share always divides exactly."""
    pick = rng.randint
    if program == "ab+":
        stock = pick(6, 48)
        return [stock, pick(2, stock - 1)]
    if program == "ab+c-":
        stock = pick(12, 85)
        return [stock, pick(2, stock - 1), pick(2, stock - 1)]
    if program == "ab/c*":
        rate, sample, target = pick(2, 16), pick(2, 9), pick(2, 12)
        return [rate * sample, sample, target]
    groups, size = pick(2, 9), pick(3, 14)
    if program == "ab*":
        return [groups, size]
    if program.startswith("ab*"):
        return [groups, size, pick(2, min(20, groups * size - 1))]
    if program.startswith("ba/"):
        return [groups, groups * size, pick(2, size - 1)]
    if program in ("ab+c*", "ab+c/"):
        scale = groups if program.endswith("/") else 1
        return [size * scale, pick(2, size - 1) * scale, groups]
    raise ValueError(f"unrecognized program {program}")


def _answer(program, values):
    stack = []
    for term in program:
        if term in "abc":
            stack.append(values["abc".index(term)])
        else:
            right, left = stack.pop(), stack.pop()
            if term == "+":
                stack.append(left + right)
            elif term == "-":
                stack.append(left - right)
            elif term == "*":
                stack.append(left * right)
            elif term == "/" and right and left % right == 0:
                stack.append(left // right)
            else:
                raise ValueError(f"invalid computation {program} on {values}")
    return stack.pop()


def _draw_pair(contrasts, extra, order, styles, rng, seen):
    first, second = contrasts
    has_extra = len(order) > len(first.details)
    alternate = list(styles)
    if first.details == second.details:
        # Keep the quantities together for "combined" versus "more". A
        # paraphrase of one sentence keeps the two passages distinct.
        alternate[0] ^= 1

    def render(problem, numbers, choices):
        details = problem.details + ((extra,) if has_extra else ())
        return " ".join(
            details[i].statements[choices[i]].format(n=numbers[i]) for i in order
        )

    for _ in range(256):
        values = _quantities(first.program, rng)
        result = _answer(first.program, values)
        other = values.copy()
        if first.program in ("ab*", "ab/c*"):
            # Ask for a total, then give that total and ask for the rate
            # or duration that produced it.
            other[-1] = result
        inverse = _answer(second.program, other)
        if has_extra:
            unrelated = rng.randint(2, 12)
            values.append(unrelated)
            other.append(unrelated)
        if result in values or inverse in other:
            continue
        if any(len(set(v)) != len(order) for v in (values, other)):
            continue
        passages = (render(first, values, styles), render(second, other, alternate))
        if passages[0] != passages[1] and seen.isdisjoint(passages):
            seen.update(passages)
            return zip(contrasts, passages, (values, other))
    raise RuntimeError(f"could not sample a distinct pair for {first}")


def examples():
    """Return fresh rows in deterministic pairs, without touching global RNG state."""
    rows = []
    seen = set()
    for family, extra, contrasts in _catalog():
        rng = Random("nano28-lessons:" + family)
        offset = rng.randrange(12)
        for pair in range(32):
            width = len(contrasts[0].details) + (pair % 2)
            # Rotate each literal role through every mention position. Shuffle
            # the remaining roles and keep that order across the contrast.
            block, target = divmod(pair // 2, width)
            position = (target + block + offset) % width
            order = [i for i in range(width) if i != target]
            rng.shuffle(order)
            order.insert(position, target)
            styles = [rng.randrange(2) for _ in order]
            literal_style = block % 2
            for problem, passage, values in _draw_pair(contrasts, extra, order, styles, rng, seen):
                details = problem.details + ((extra,) if pair % 2 else ())
                facts = [values[i] for i in order]
                expression = [
                    order.index("abc".index(term)) if term in "abc"
                    else "//" if term == "/" else term
                    for term in problem.program
                ]
                rows.append({
                    "family": family,
                    "passage": passage,
                    "facts": facts,
                    "extract": details[target].questions[literal_style],
                    "index": order.index(target),
                    "compute": problem.questions[(pair // 4) % 2],
                    "expression": expression,
                })
    return rows
