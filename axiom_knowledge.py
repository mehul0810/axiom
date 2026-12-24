"""Offline reference lookup. Only reviewed, bundled text can enter a result."""

from __future__ import annotations

import re
from typing import NamedTuple

MAX_QUERY_CHARS = 8192
MAX_CONTEXT_CHARS = 700
MAX_CARDS = 3


class _Card(NamedTuple):
    source: str
    api: str      # Distinctive identifiers, qualified names and calls such as fetch().
    topics: str   # Words and hyphenated word pairs require a matching domain.
    fact: str


# Source labels name the API or documentation section. These are original
# summaries, never fetched at runtime. Keep each entry independently useful.
_CARDS = {
    # Checked in Blender 5.3.0, factory startup. https://docs.blender.org/api/
    "blender": (
        _Card("Blender 5.3 Mesh", "from_pydata bpy.data.meshes.new", "mesh meshes geometry vertex vertices faces topology",
              "In Object Mode, mesh.from_pydata(vertices, edges, faces) accepts an empty edge list "
              "to infer edges from faces. Check mesh.validate() for repairs, then call mesh.update()."),
        _Card("Blender 5.3 Collection", "bpy.data.collections.new", "collection collections link objects scene",
              "For c = bpy.data.collections.new(name), scene.collection.children.link(c) adds c "
              "to the scene. Use c.objects.link(obj) to include a newly created object in c."),
        _Card("Blender 5.3 Object.copy", "", "duplicate duplicates clone copy shared sharing instances datablock",
              "For a mesh object, dup = obj.copy() shares obj.data. Assign dup.data = obj.data.copy() "
              "for independent geometry. Link dup to the intended collection."),
        _Card("Blender 5.3 Object.matrix_world", "matrix_world", "world local coordinates transforms transform world-space local-space",
              "For a mesh vertex, obj.matrix_world @ vertex.co gives its world position. "
              "For an invertible transform, obj.matrix_world.inverted() @ world_point gives local coordinates."),
        _Card("Blender 5.3 bmesh", "bmesh from_edit_mesh update_edit_mesh", "edit_mode edit-mode",
              "In Edit Mode use bmesh.from_edit_mesh(mesh) and bmesh.update_edit_mesh(mesh). "
              "For an independent bmesh.new(), write changes with bm.to_mesh(mesh) in Object Mode and free bm."),
        _Card("Blender 5.3 bpy.ops", "bpy.ops mode_set select_set", "operators operator mode context poll selection",
              "Operators depend on context. Check the operator's poll() before calling it. "
              "obj.select_set(True) and bpy.context.view_layer.objects.active = obj are separate steps."),
        _Card("Blender 5.3 ShaderNodeBsdfPrincipled", "shadernodebsdfprincipled", "material materials bsdf shader shaders nodes principled pbr",
              "Identify the Principled node by node.type == 'BSDF_PRINCIPLED'. "
              "Link its BSDF output to the Material Output node's Surface input with node_tree.links.new()."),
        _Card("Blender 5.3 Scene.camera", "to_track_quat", "camera cameras framing",
              "Set scene.camera to the linked camera object. For an unparented camera, aim local -Z "
              "at a distinct target using (target - cam.location).to_track_quat('-Z', 'Y').to_euler()."),
        _Card("Blender 5.3 AreaLight", "bpy.data.lights.new", "lights light lighting softbox area-light",
              "bpy.data.lights.new(name, type='AREA') creates light data. Set energy and size on "
              "the data, then place and orient the linked light object."),
        _Card("Blender 5.3 RenderSettings", "resolution_percentage resolution_x resolution_y", "render rendering resolution renders dimensions",
              "With r = scene.render, r.resolution_percentage scales r.resolution_x and r.resolution_y. "
              "At 100 percent these dimensions give the full output size before cropping."),
        _Card("Blender 5.3 ImageFormatSettings", "film_transparent", "transparent transparency alpha png rgba format",
              "For a transparent PNG background use scene.render.film_transparent = True. "
              "On scene.render.image_settings set file_format = 'PNG' and color_mode = 'RGBA'."),
        _Card("Blender 5.3 Scene", "frame_start frame_end fps_base", "timeline frames fps framerate frame-rate frame-range duration playback",
              "scene.frame_start and scene.frame_end define the inclusive frame range. "
              "The effective frame rate is scene.render.fps / scene.render.fps_base. scene.frame_set(f) evaluates frame f."),
        _Card("Blender 5.3 keyframe_insert", "keyframe_insert frame_set", "animation animate keyframes keyframe key-frame key-frames",
              "Assign a property before obj.keyframe_insert(data_path='location', frame=f). "
              "Use scene.frame_set(f) to evaluate animation at a frame."),
        _Card("Blender 5.3 BevelModifier", "bevelmodifier", "bevel bevels bevelled beveled",
              "obj.modifiers.new('Bevel', 'BEVEL') returns a modifier. Set its width and segments "
              "on the modifier itself. Object scale affects the visible bevel width."),
    ),
    # https://developer.wordpress.org/reference/functions/ and /reference/classes/wpdb/prepare/
    "wordpress": (
        _Card("WordPress add_filter / add_action", "add_action add_filter apply_filters do_action", "hook hooks filter filters action actions priority",
              "Filter callbacks return the value passed to the next callback. Actions ignore return values. "
              "Both registrations default to priority 10 and one accepted argument."),
        _Card("WordPress add_shortcode", "add_shortcode shortcode_atts", "shortcode shortcodes",
              "Register a unique tag with add_shortcode(). The callback returns replacement text. "
              "Direct output can appear before the surrounding content."),
        _Card("WordPress wp_enqueue_script / wp_enqueue_style", "wp_enqueue_script wp_enqueue_style wp_enqueue_scripts admin_enqueue_scripts",
              "enqueue scripts styles stylesheet stylesheets dependencies",
              "Use wp_enqueue_scripts for front-end assets and admin_enqueue_scripts for admin assets. "
              "The third argument of wp_enqueue_script() and wp_enqueue_style() lists dependency handles."),
        _Card("WordPress wp_reset_postdata", "wp_query wp_reset_postdata", "secondary-query custom-loop",
              "A secondary WP_Query loop calling the_post() changes the global post. "
              "Call wp_reset_postdata() after that loop to restore the main query's post for template tags."),
        _Card("WordPress wpdb::prepare", "wpdb", "sql placeholders",
              "Use $wpdb->prepare() with unquoted %s for strings and %d for integers. "
              "Supply one value per placeholder. For LIKE, bind the full pattern as a value."),
        # https://developer.wordpress.org/apis/security/nonces/
        _Card("WordPress Nonces", "wp_create_nonce wp_nonce_field wp_verify_nonce check_admin_referer check_ajax_referer current_user_can",
              "nonce nonces csrf capabilities capability",
              "A WordPress nonce helps prevent CSRF but can be replayed. For protected form actions "
              "verify the action-specific nonce and check current_user_can() for the relevant capability and object."),
        # https://developer.wordpress.org/apis/security/escaping/
        _Card("WordPress Escaping Data", "esc_html esc_attr esc_url wp_kses_post", "escape escaping",
              "Escape at output for the destination. Use esc_html() for plain HTML text, esc_url() for "
              "URLs and esc_attr() for other HTML attribute values. wp_kses_post() allows permitted post HTML."),
        # https://developer.wordpress.org/rest-api/extending-the-rest-api/adding-custom-endpoints/
        _Card("WordPress REST API Handbook", "register_rest_route rest_api_init permission_callback", "rest endpoint endpoints routes route",
              "Call register_rest_route() on rest_api_init. Specify methods and a permission_callback. "
              "For protected resources check the caller's capability on the requested object."),
    ),
    # https://www.php.net/manual/en/ under the named function
    "php": (
        _Card("PHP Manual empty", "",
              "empty() remove-empty removing-empty discard-empty drop-empty filtering-empty filter-empty",
              "empty('0') is true. For strings, test $value !== '' to keep every nonempty string. "
              "Use strict comparisons to distinguish numeric strings."),
        _Card("PHP Manual array_filter", "array_filter array_values", "filtering reindex empty-strings falsey falsy",
              "array_filter() preserves keys. Omitting the callback drops all falsey values, "
              "including '0'. Use array_values() only when the result needs consecutive integer keys."),
        _Card("PHP Manual in_array", "in_array", "membership",
              "in_array($needle, $values, true) checks types as well as values. "
              "The default loose comparison can match values of different types."),
        _Card("PHP Manual array_key_exists", "array_key_exists isset()", "isset missing-key key-exists",
              "array_key_exists($key, $array) is true for a present key with a null value. "
              "isset($array[$key]) is false for both missing keys and null values."),
        _Card("PHP Manual json_encode", "json_encode", "encode-json serialize-json",
              "json_encode() encodes a PHP array with gaps in its numeric keys as a JSON object. "
              "Use array_values() before encoding when the intended result is a JSON list."),
        _Card("PHP Manual json_decode", "json_decode json_throw_on_error", "json",
              "json_decode($text, true, 512, JSON_THROW_ON_ERROR) maps objects to arrays and throws "
              "JsonException on malformed JSON (PHP 7.3+). Valid JSON null still decodes to null."),
    ),
    # https://docs.python.org/3/library/ and https://docs.python.org/3/howto/sorting.html
    "python": (
        _Card("Python dictionary views", "dict.keys dict.get", "two-dicts two-dictionaries dictionary-keys missing-keys",
              "a.keys() | b.keys() gives distinct keys from either dict. Use a shared sentinel = object() "
              "with get(key, sentinel) to distinguish absent keys from None. Return keys unchanged unless asked to transform them."),
        _Card("Python csv", "csv.reader csv.writer dictreader dictwriter", "csv tsv comma-separated tab-separated",
              "Open text files with newline='' for csv.reader and csv.writer so the csv module "
              "handles quoted line breaks. Use csv.DictReader for rows keyed by column name."),
        _Card("Python json", "json.load json.loads json.dump json.dumps jsondecodeerror", "json",
              "json.load(file) reads a stream. json.loads(text) parses a string. "
              "Invalid JSON raises json.JSONDecodeError. json.dumps(value) returns text. "
              "json.dump(value, file) writes to a text stream."),
        _Card("Python pathlib", "pathlib read_text write_text", "paths",
              "Path.read_text(encoding='utf-8') reads the whole file. Path.write_text() overwrites "
              "existing contents. For large text files iterate over a stream from Path.open()."),
        _Card("Python pathlib.Path.iterdir", "iterdir path.glob path.rglob", "glob rglob directory-listing list-files",
              "Path.iterdir() yields immediate children in arbitrary order. Path.rglob(pattern) searches recursively. "
              "Filter with p.is_file() for files only and use sorted() for deterministic order."),
        _Card("Python collections.Counter", "collections.counter counter() most_common",
              "counter frequency frequencies count-occurrences multiset occurrence-per",
              "collections.Counter counts hashable items from an iterable. Indexing a missing item returns zero. "
              "For ordered matching, count the available items, then consume one positive count per match "
              "while scanning the other sequence. most_common(n) breaks ties in first-seen order."),
        # https://docs.python.org/3/library/stdtypes.html#dict.fromkeys
        _Card("Python dict.fromkeys", "dict.fromkeys", "distinct dedupe deduplicate deduplication ordered-set remove-duplicates",
              "For hashable values, list(dict.fromkeys(values)) keeps one copy of each value in first "
              "occurrence order, including repeated values. A set does not guarantee this order."),
        _Card("Python re", "re.match re.search re.fullmatch", "regex regexp regexes regular-expression regular-expressions",
              "re.match starts at the beginning, re.search scans for the first match and re.fullmatch "
              "requires the whole string to match. Each returns None when there is no match."),
        _Card("Python Sorting HOWTO", "sorted() list.sort", "sort sorted sorting",
              "sorted(iterable, key=fn) builds a new list. list.sort(key=fn) mutates the list "
              "and returns None. Both preserve the relative order of items with equal keys."),
        _Card("Python asyncio.gather", "asyncio", "gather coroutines concurrent",
              "await asyncio.gather(*aws) collects results in input order. By default the first "
              "exception propagates while other submitted awaitables continue running."),
    ),
    # https://developer.mozilla.org/en-US/docs/ under Web/API and Web/JavaScript/Reference
    "javascript": (
        _Card("MDN String.prototype.replace", "string.prototype.replace", "camelcase kebab-case capital-letter capital-letters",
              "In replace(/[A-Z]/g, callback), each ASCII uppercase character is matched independently, "
              "including initial and consecutive capitals. The callback receives the matched character."),
        _Card("MDN Using Fetch", "abortcontroller fetch() window.fetch fetch-api", "fetch fetching http",
              "fetch() can fulfill on HTTP errors such as 404. Check response.ok before parsing "
              "a success payload. Pass an AbortController's signal to fetch to support cancellation."),
        _Card("MDN Promise.all", "promise.all allsettled", "promise promises concurrency concurrent",
              "Promise.all preserves input order on success. Its first rejection does not cancel "
              "other operations. Promise.allSettled waits for every outcome."),
        _Card("MDN Array.prototype.sort", "array.prototype.sort array.sort tosorted", "sort sorted sorting",
              "array.sort() mutates the array and defaults to string ordering. For finite numbers, "
              "[...items].sort((a, b) => a - b) sorts a shallow copy in ascending order."),
        _Card("MDN JSON.parse / JSON.stringify", "json.parse json.stringify", "json",
              "JSON.parse(text) throws SyntaxError for malformed JSON. By default JSON.stringify "
              "omits object properties with undefined values and writes null for undefined array items."),
        _Card("MDN Nullish coalescing", "nullish-coalescing", "nullish undefined fallback",
              "a ?? b evaluates b only when a is null or undefined. Unlike || it preserves 0, "
              "false and the empty string."),
        _Card("MDN EventTarget.removeEventListener", "addeventlistener removeeventlistener", "listeners listener",
              "Remove a listener on the same target with the same event type, callback identity "
              "and capture flag. A fresh closure with identical code has a different identity."),
        # https://react.dev/reference/react/useEffect
        _Card("React useEffect", "useeffect", "react-effect react-effects",
              "Return a cleanup function from useEffect to undo its setup. React runs cleanup before "
              "setting up again after dependencies change and when the component unmounts."),
        # https://nodejs.org/api/fs.html
        _Card("Node.js fsPromises.readFile", "fs.readfile fs.promises.readfile fspromises.readfile", "readfile",
              "With readFile imported from 'node:fs/promises', await readFile(path, 'utf8') returns "
              "text. Omitting the encoding returns a Buffer. With 'node:fs', pass a callback as the last argument."),
    ),
}

_HINTS = {
    "blender": r"\b(?:bpy|bmesh|blender)\b",
    "wordpress": r"\b(?:wordpress\b|woocommerce\b|wp\b|wp_|wpdb\b)",
    "php": r"\bphp\b",
    "python": r"\bpython\d*\b|\bfrom\s+(?:csv|json|collections|re)\s+import\b",
    "javascript": r"\b(?:javascript|typescript|js|tsx?|jsx|reactjs|nodejs|useeffect|node:fs|fs/promises)\b",
}

# A filename is a fallback language hint. "lib/sort.js" is not a request to sort.
_SOURCE_PATH = re.compile(
    r"(?<![\w./\\-])[\w./\\-]*\.(?:(?P<python>pyi?)|(?P<javascript>[cm]?jsx?|tsx?)|"
    r"(?P<php>php)|(?P<blender>blend))\b", re.I,
)
_RELATED = {"php": "wordpress", "wordpress": "php", "python": "blender", "blender": "python"}


def _terms(query: str) -> set[str]:
    """Keep API notation distinct from prose such as 'promise all' or 'fetch'."""
    # Preserve module paths such as fs/promises as a unit.
    terms = set(re.findall(r"\b\w+(?:/\w+)*\b", query))
    terms.update(re.findall(r"\b\w+(?:\.\w+)+\b", query))
    terms.update(name + "()" for name in re.findall(r"(?<![\w.>:])(\w+)\s*\(", query))
    terms.update(a + "-" + b for a, b in re.findall(r"\b(\w+)[\s-]+(?=(\w+)\b)", query))
    return terms


def without_source_paths(text: str) -> str:
    return _SOURCE_PATH.sub(" ", text[:MAX_QUERY_CHARS])


def lookup(text: str) -> str:
    """For a named API lookup, require evidence for the member itself."""
    notes = retrieve(text)
    names = re.findall(r"\b(?:[a-zA-Z_]\w*\.)+([a-zA-Z_]\w*)\b", without_source_paths(text))
    if names:
        # A general topic like "mesh" or "json" does not establish the
        # existence of an unfamiliar method on that object.
        terms = set(re.findall(r"\w+", notes.casefold()))
        if not all(name.casefold() in terms for name in names):
            return ""
    return notes


def infer_domains(text: str) -> set[str]:
    """Prefer named languages and frameworks to extensions of input files."""
    raw = text[:MAX_QUERY_CHARS]
    query = without_source_paths(raw)
    hints = {name for name, pattern in _HINTS.items() if re.search(pattern, query, re.I)}
    if re.search(r"\bReact\b", query):
        hints.add("javascript")
    if not hints or hints == {"wordpress"}:
        hints.update(match.lastgroup for match in _SOURCE_PATH.finditer(raw))
    if re.search(r"\bwp-(?:content|admin|includes)[/\\]", raw, re.I):
        hints.add("wordpress")
    if "blender" in hints:
        hints.discard("python")
    return hints


def retrieve(text: str, domain: str | None = None) -> str:
    """Rank unique term matches, preferring API names over general vocabulary."""
    if domain is not None and domain not in _CARDS:
        return ""
    query = without_source_paths(text)
    terms = _terms(query.lower())
    hints = infer_domains(text)
    if domain is None and not re.search(_HINTS["python"], query, re.I):
        # Listing filenames alone is not evidence for Python directory APIs.
        terms.discard("list-files")

    ranked = []
    for name, cards in _CARDS.items():
        if domain is not None:
            if name != domain and not (domain == "php" and name == "wordpress"):
                continue
        elif hints and name not in hints and _RELATED.get(name) not in hints:
            continue
        for card in cards:
            exact = len(terms.intersection(card.api.split()))
            if not exact and name != domain and name not in hints:
                continue
            topics = terms.intersection(card.topics.split())
            if exact or topics:
                ranked.append((exact, sum(2 if "-" in topic else 1 for topic in topics), card))

    # Stable ties follow editorial order. Never emit partial guidance or echo the query.
    lines = []
    for _, _, card in sorted(ranked, key=lambda item: item[:2], reverse=True)[:MAX_CARDS]:
        line = f"[{card.source}] {card.fact}"
        if len("\n".join([*lines, line])) <= MAX_CONTEXT_CHARS:
            lines.append(line)
    return "\n".join(lines)
