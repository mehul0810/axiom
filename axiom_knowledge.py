"""Offline reference lookup. Only reviewed, bundled text can enter a result."""

from __future__ import annotations

import re
from typing import NamedTuple

MAX_QUERY_CHARS = 8192
MAX_CONTEXT_CHARS = 700
MAX_CARDS = 3


class _Card(NamedTuple):
    source: str
    api: str      # Distinctive names can identify a topic without a language hint.
    topics: str   # Ordinary words require a matching language or framework.
    fact: str


# Source labels name the API or documentation section. These are original
# summaries, never fetched at runtime. Keep each entry independently useful.
_CARDS = {
    # Checked in Blender 5.3.0, factory startup. https://docs.blender.org/api/
    "blender": (
        _Card("Blender 5.3 Mesh", "from_pydata", "mesh meshes geometry vertices faces topology",
              "In Object Mode, mesh.from_pydata(vertices, edges, faces) accepts an empty edge list "
              "to infer edges from faces. Check mesh.validate() for repairs, then call mesh.update()."),
        _Card("Blender 5.3 Collection", "", "collection collections link objects scene",
              "For c = bpy.data.collections.new(name), scene.collection.children.link(c) adds c "
              "to the scene. Use c.objects.link(obj) to include a newly created object in c."),
        _Card("Blender 5.3 Object.copy", "", "duplicate duplicates clone copy shared sharing instances datablock",
              "For a mesh object, dup = obj.copy() shares obj.data. Assign dup.data = obj.data.copy() "
              "for independent geometry. Link dup to the intended collection."),
        _Card("Blender 5.3 Object.matrix_world", "matrix_world", "world local coordinates transforms transform",
              "For a mesh vertex, obj.matrix_world @ vertex.co gives its world position. "
              "For an invertible transform, obj.matrix_world.inverted() @ world_point gives local coordinates."),
        _Card("Blender 5.3 bmesh", "bmesh from_edit_mesh update_edit_mesh", "edit_mode",
              "In Edit Mode use bmesh.from_edit_mesh(mesh) and bmesh.update_edit_mesh(mesh). "
              "For an independent bmesh.new(), write changes with bm.to_mesh(mesh) in Object Mode and free bm."),
        _Card("Blender 5.3 bpy.ops", "mode_set select_set", "operators operator mode context poll selection",
              "Operators depend on context. Check the operator's poll() before calling it. "
              "obj.select_set(True) and bpy.context.view_layer.objects.active = obj are separate steps."),
        _Card("Blender 5.3 ShaderNodeBsdfPrincipled", "shadernodebsdfprincipled", "material materials bsdf shader shaders nodes principled pbr",
              "Identify the Principled node by node.type == 'BSDF_PRINCIPLED'. "
              "Link its BSDF output to the Material Output node's Surface input with node_tree.links.new()."),
        _Card("Blender 5.3 Scene.camera", "to_track_quat", "camera cameras framing",
              "Set scene.camera to the linked camera object. For an unparented camera, aim local -Z "
              "at a distinct target using (target - cam.location).to_track_quat('-Z', 'Y').to_euler()."),
        _Card("Blender 5.3 AreaLight", "", "lights light lighting softbox",
              "bpy.data.lights.new(name, type='AREA') creates light data. Set energy and size on "
              "the data, then place and orient the linked light object."),
        _Card("Blender 5.3 RenderSettings", "resolution_percentage resolution_x resolution_y", "render rendering resolution renders dimensions",
              "With r = scene.render, r.resolution_percentage scales r.resolution_x and r.resolution_y. "
              "At 100 percent these dimensions give the full output size before cropping."),
        _Card("Blender 5.3 ImageFormatSettings", "film_transparent", "transparent transparency alpha png rgba format",
              "For a transparent PNG background use scene.render.film_transparent = True. "
              "On scene.render.image_settings set file_format = 'PNG' and color_mode = 'RGBA'."),
        _Card("Blender 5.3 Scene", "frame_start frame_end fps_base", "timeline frames fps framerate duration playback",
              "scene.frame_start and scene.frame_end define the inclusive frame range. "
              "The effective frame rate is scene.render.fps / scene.render.fps_base. scene.frame_set(f) evaluates frame f."),
        _Card("Blender 5.3 keyframe_insert", "keyframe_insert frame_set", "animation animate keyframes keyframe",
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
        _Card("WordPress wp_enqueue_script", "wp_enqueue_script wp_enqueue_scripts admin_enqueue_scripts", "enqueue scripts dependencies",
              "Enqueue front-end scripts on wp_enqueue_scripts and admin scripts on admin_enqueue_scripts. "
              "Pass registered dependency handles in the third argument of wp_enqueue_script()."),
        _Card("WordPress wpdb::prepare", "wpdb", "sql placeholders",
              "Use $wpdb->prepare() with unquoted %s for strings and %d for integers. "
              "Supply one value per placeholder. For LIKE, bind the full pattern as a value."),
        # https://developer.wordpress.org/apis/security/nonces/
        _Card("WordPress Nonces", "wp_verify_nonce check_admin_referer check_ajax_referer current_user_can", "nonce nonces csrf capabilities capability",
              "A WordPress nonce helps prevent CSRF but can be replayed. For protected form actions "
              "verify the action-specific nonce and check current_user_can() for the relevant capability and object."),
        # https://developer.wordpress.org/rest-api/extending-the-rest-api/adding-custom-endpoints/
        _Card("WordPress REST API Handbook", "register_rest_route rest_api_init permission_callback", "rest endpoint endpoints routes route",
              "Call register_rest_route() on rest_api_init. Specify methods and a permission_callback. "
              "For protected resources check the caller's capability on the requested object."),
    ),
    # https://www.php.net/manual/en/ under the named function
    "php": (
        _Card("PHP Manual array_filter", "array_filter array_values", "filtering reindex",
              "array_filter() preserves keys. Omitting the callback drops all falsey values, "
              "including '0'. Use array_values() only when the result needs consecutive integer keys."),
        _Card("PHP Manual in_array", "in_array", "membership",
              "in_array($needle, $values, true) checks types as well as values. "
              "The default loose comparison can match values of different types."),
        _Card("PHP Manual json_decode", "json_decode json_throw_on_error", "json",
              "json_decode($text, true, 512, JSON_THROW_ON_ERROR) maps objects to arrays and throws "
              "JsonException on malformed JSON (PHP 7.3+). Valid JSON null still decodes to null."),
    ),
    # https://docs.python.org/3/library/ and https://docs.python.org/3/howto/sorting.html
    "python": (
        _Card("Python csv", "dictreader dictwriter", "csv tsv",
              "Open text files with newline='' for csv.reader and csv.writer so the csv module "
              "handles quoted line breaks. Use csv.DictReader for rows keyed by column name."),
        _Card("Python json", "jsondecodeerror", "json",
              "json.load(file) reads a stream. json.loads(text) parses a string. "
              "Malformed documents raise json.JSONDecodeError. json.dumps(value) returns text."),
        _Card("Python pathlib", "pathlib", "paths read_text write_text glob rglob",
              "Path.read_text(encoding='utf-8') reads the whole file. Path.write_text() overwrites "
              "existing contents. For large text files iterate over a stream from Path.open()."),
        _Card("Python Sorting HOWTO", "", "sort sorted sorting",
              "sorted(iterable, key=fn) builds a new list. list.sort(key=fn) mutates the list "
              "and returns None. Both preserve the relative order of items with equal keys."),
        _Card("Python asyncio.gather", "asyncio", "gather coroutines concurrent",
              "await asyncio.gather(*aws) collects results in input order. By default the first "
              "exception propagates while other submitted awaitables continue running."),
    ),
    # https://developer.mozilla.org/en-US/docs/ under Web/API and Web/JavaScript/Reference
    "javascript": (
        _Card("MDN Using Fetch", "abortcontroller", "fetch fetching http",
              "fetch() can fulfill on HTTP errors such as 404. Check response.ok before parsing "
              "a success payload. Pass an AbortController's signal to fetch to support cancellation."),
        _Card("MDN Promise.all", "allsettled", "promise promises concurrency concurrent",
              "Promise.all preserves input order on success. Its first rejection does not cancel "
              "other operations. Promise.allSettled waits for every outcome."),
        _Card("MDN Array.prototype.sort", "tosorted", "sort sorted sorting",
              "array.sort() mutates the array and defaults to string ordering. For finite numbers, "
              "[...items].sort((a, b) => a - b) sorts a shallow copy in ascending order."),
        _Card("MDN Nullish coalescing", "", "nullish undefined fallback",
              "a ?? b evaluates b only when a is null or undefined. Unlike || it preserves 0, "
              "false and the empty string."),
        _Card("MDN EventTarget.removeEventListener", "addeventlistener removeeventlistener", "listeners listener",
              "Remove a listener on the same target with the same event type, callback identity "
              "and capture flag. A fresh closure with identical code has a different identity."),
    ),
}

_HINTS = {
    "blender": r"\b(?:bpy|bmesh|blender)\b|\.blend\b",
    "wordpress": r"\b(?:wordpress\b|woocommerce\b|wp\b|wp_|wpdb\b)",
    "php": r"\bphp\b",
    "python": r"\bpython\d*\b|\.pyi?\b",
    "javascript": r"\b(?:javascript|typescript|js|tsx?|jsx|reactjs|nodejs)\b|\.[cm]js\b",
}


def retrieve(text: str, domain: str | None = None) -> str:
    """Rank unique term matches, preferring API names over general vocabulary."""
    query = text[:MAX_QUERY_CHARS].lower()
    words = set(re.findall(r"[a-z0-9_]+", query))
    hints = {name for name, pattern in _HINTS.items() if re.search(pattern, query)}
    if domain is not None and domain not in _CARDS:
        return ""
    if domain is None and "blender" in hints:
        hints.discard("python")

    ranked = []
    for name, cards in _CARDS.items():
        if domain is not None and name != domain and not (domain == "php" and name == "wordpress"):
            continue
        for card in cards:
            exact = len(words.intersection(card.api.split()))
            if not exact and name != domain and name not in hints:
                continue
            score = 10 * exact + len(words.intersection(card.topics.split()))
            if score:
                ranked.append((score, card))

    # Stable ties follow editorial order. Never emit partial guidance or echo the query.
    lines = []
    for _, card in sorted(ranked, key=lambda item: -item[0])[:MAX_CARDS]:
        line = f"[{card.source}] {card.fact}"
        if len("\n".join([*lines, line])) <= MAX_CONTEXT_CHARS:
            lines.append(line)
    return "\n".join(lines)
