"""Independent transfer packet. Keep separate from the public regression suite."""

from evals.workflow_cases import blender, chat, js, php, py, reason, tool


CASES = [
    py("transfer_outage",
       "Define outage(codes) returning the longest consecutive run of HTTP 500 through 599 "
       "responses in a list of integer status codes. Return zero if none.",
       """assert outage([]) == outage([200, 499, 600]) == 0
assert outage([500, 502, 599, 200, 503]) == 3
assert outage([404, 500, 499, 503, 503]) == 2
assert outage([500, 500, 500, 500]) == 4""",
       """def outage(codes):
    longest = streak = 0
    for code in codes:
        streak = streak + 1 if 500 <= code <= 599 else 0
        longest = max(longest, streak)
    return longest"""),
    py("transfer_backfill",
       "Define backfill(samples) returning a new list replacing each None with the next "
       "non-None sample to its right. Leave trailing gaps as None. Preserve the input.",
       """samples = [None, None, 0, None, 'ok', None, None]
assert backfill(samples) == [0, 0, 0, 'ok', 'ok', None, None]
assert samples == [None, None, 0, None, 'ok', None, None]
assert backfill([None, '', 7]) == ['', '', 7]
assert backfill([None]) == [None]
empty = []
assert backfill(empty) == [] and backfill(empty) is not empty""",
       """def backfill(samples):
    result = list(samples)
    for i in range(len(result)-2, -1, -1):
        if result[i] is None:
            result[i] = result[i+1]
    return result"""),
    py("transfer_inventory",
       "Define shortfall(required, available) for lists of part names, one occurrence per "
       "unit. Return a list of missing units in request order. Each available unit satisfies "
       "only the earliest unfilled request for its name. Keep both inputs unchanged.",
       """req = ['A','B','A','C','B','A']
stock = ['C','A','D']
assert shortfall(req, stock) == ['B','A','B','A']
assert req == ['A','B','A','C','B','A'] and stock == ['C','A','D']
assert shortfall(['x','x'], ['x','x','x']) == []
assert shortfall([], []) == [] and shortfall(['a','A'], ['A']) == ['a']""",
       """from collections import Counter
def shortfall(required, available):
    stock = Counter(available)
    result = []
    for name in required:
        if stock[name]:
            stock[name] -= 1
        else:
            result.append(name)
    return result"""),
    php("transfer_cache",
        "load_banner() using existing WordPress get_transient('home_banner') exactly once. "
        "If and only if it returns false, return the result of existing build_banner(). "
        "Otherwise return the cached string, even if empty.",
        """function get_transient($k) {
    if ($k !== 'home_banner') exit(1);
    $GLOBALS['reads']++;
    return $GLOBALS['cached'];
}
function build_banner() { $GLOBALS['builds']++; return 'rebuilt'; }
$reads = $builds = 0;
foreach (['0', '', 'hello', false] as $cached) {
    if (load_banner() !== ($cached === false ? 'rebuilt' : $cached)) exit(1);
}
if ($reads !== 4 || $builds !== 1) exit(1);""",
        """function load_banner() {
    $value = get_transient('home_banner');
    return $value === false ? build_banner() : $value;
}"""),
    php("transfer_enqueue",
        "load_gallery() for a WordPress theme. Only if existing is_singular('album') is true, "
        "call existing wp_enqueue_script once with handle 'gallery', source '/js/gallery.js', "
        "dependencies ['jquery'], version string '2.0' and boolean true for the fifth argument.",
        """function is_singular($type) {
    if ($type !== 'album') exit(1);
    return $GLOBALS['album'];
}
function wp_enqueue_script(...$args) { $GLOBALS['calls'][] = $args; }
$calls = [];
$album = false;
load_gallery();
if ($calls !== []) exit(1);
$album = true;
load_gallery();
if ($calls !== [['gallery','/js/gallery.js',['jquery'],'2.0',true]]) exit(1);""",
        """function load_gallery() {
    if (is_singular('album')) wp_enqueue_script('gallery','/js/gallery.js',['jquery'],'2.0',true);
}"""),
    php("transfer_header",
        "header_values($lines,$name) for a list of HTTP header strings. Ignore lines without "
        "a colon. Match the trimmed name before the first colon case-insensitively. Return a "
        "list of all trimmed matching values in order, preserving duplicates and empty strings.",
        """if (header_values(['X: 0',' x :a:b ','X','Xx:4','x:', 'X: 0'],'x') !== ['0','a:b','','0']) exit(1);
if (header_values([], 'Y') !== [] || header_values(['A:1'],'B') !== []) exit(1);
if (header_values(['date: 12:30:00'], 'DATE') !== ['12:30:00']) exit(1);""",
        """function header_values($lines,$name) {
    $out = [];
    foreach ($lines as $line) {
        $parts = explode(':', $line, 2);
        if (count($parts) === 2 && strcasecmp(trim($parts[0]),$name) === 0) $out[] = trim($parts[1]);
    }
    return $out;
}"""),
    js("transfer_carousel",
       "slideIndex(current,delta,count) returning the new zero-based carousel index after "
       "an integer delta in either direction. Wrap repeatedly. Return -1 if count is zero.",
       """check(slideIndex(0,-9,4),3); check(slideIndex(2,10,4),0);
check(slideIndex(0,-4,4),0); check(slideIndex(0,7,1),0);
check(slideIndex(0,1,0),-1); check(slideIndex(2,0,5),2);""",
       "function slideIndex(current,delta,count) { return count ? ((current+delta)%count+count)%count : -1; }"),
    js("transfer_patch",
       "patchRow(rows,id,patch) returning a new array. Shallow-merge patch over each object "
       "whose id strictly equals id, creating a new object for each match. Keep other object "
       "references and leave the original array and objects unchanged.",
       """const rows = [{id:1,on:true},{id:'1'},{id:1,n:2}];
const out = patchRow(rows,1,{on:false});
check(out,[{id:1,on:false},{id:'1'},{id:1,n:2,on:false}]);
check(rows,[{id:1,on:true},{id:'1'},{id:1,n:2}]);
check(out[1] === rows[1] && out[0] !== rows[0] && out[2] !== rows[2],true);
check(patchRow(rows,1,{})[0] === rows[0],false);
check(patchRow(rows,3,{}) === rows,false); check(patchRow([],1,{}),[]);""",
       "function patchRow(rows,id,patch) { return rows.map(r => r.id === id ? {...r,...patch} : r); }"),
    js("transfer_filename",
       "numbered(path,n) inserting '-' plus the positive integer n before the last extension "
       "of a Unix file path. A dot is an extension separator only if neither first nor last in "
       "the basename. For a basename ending in a dot or without extension append the suffix.",
       """check(numbered('v.2/art.tar.gz',3),'v.2/art.tar-3.gz');
check(numbered('v.2/doc',12),'v.2/doc-12'); check(numbered('.env',1),'.env-1');
check(numbered('.draft.js',4),'.draft-4.js'); check(numbered('x.',2),'x.-2');
check(numbered('/dir/.gitignore',7),'/dir/.gitignore-7');""",
       """function numbered(path,n) {
  const dot = path.lastIndexOf('.');
  const at = dot > path.lastIndexOf('/')+1 && dot < path.length-1 ? dot : path.length;
  return path.slice(0,at)+'-'+n+path.slice(at);
}"""),
    blender("transfer_markers",
            "In a scene without timeline markers, create exactly two, named In at frame 8 "
            "and Out at frame 72. Leave the current frame at 1.",
            """assert sorted((m.name,m.frame) for m in scene.timeline_markers) == [('In',8),('Out',72)]
assert scene.frame_current == 1""",
            "scene.timeline_markers.new('In', frame=8)\n    scene.timeline_markers.new('Out', frame=72)"),
    blender("transfer_proxy",
            "Set obj's viewport display type to wireframe, enable its name display and "
            "exclude it from renders. Keep the other cube solid or textured, renderable "
            "and sharing the same mesh with obj.",
            """assert obj.display_type == 'WIRE' and obj.show_name and obj.hide_render
assert twin.display_type in {'SOLID','TEXTURED'} and not twin.hide_render
assert obj.data == twin.data == original""",
            "obj.display_type = 'WIRE'\n    obj.show_name = True\n    obj.hide_render = True"),
    blender("transfer_array",
            "Give obj one unapplied Array modifier with count 6. Disable relative offset "
            "and enable constant offset of (0, 2.5, 0). Preserve the shared base mesh.",
            """assert len(obj.modifiers) == 1
m = obj.modifiers[0]
assert m.type == 'ARRAY' and m.count == 6
assert not m.use_relative_offset and m.use_constant_offset
assert tuple(m.constant_offset_displace) == (0,2.5,0)
assert obj.data == twin.data == original and [tuple(v.co) for v in original.vertices] == positions""",
            """m = obj.modifiers.new('Repeat','ARRAY')
    m.count = 6
    m.use_relative_offset = False
    m.use_constant_offset = True
    m.constant_offset_displace = (0,2.5,0)"""),
    reason("transfer_coverage",
           "Of 80 pages, 51 have alt text, 37 have captions, and 20 have both. How many "
           "have neither? Give the integer.", "12"),
    reason("transfer_sampling",
           "A request took 100 ms on average over 8 runs. After two more runs averaging "
           "250 ms, what is the new average across all ten? Give integer milliseconds without units.", "130"),
    reason("transfer_break_even",
           "Plan A costs 18 credits plus 2 per export. Plan B costs 5 credits per export "
           "with no fixed fee. What is the smallest integer export count where A is strictly cheaper?", "7"),
    chat("transfer_mapping",
         "For build reports, use P for passed, F for failed and S for skipped. Keep the order "
         "and return the codes concatenated without spaces.",
         "The four jobs passed, failed, skipped and passed. The failed job passed on retry. "
         "Report only the final state for each job.", "PPSP"),
    chat("transfer_glossary",
         "Use our glossary in release notes. A workspace is a studio and a board is a canvas. "
         "Preserve text inside backticks, including the backticks.",
         "Return just this line with glossary substitutions applied: Open a board in the workspace using `board`.",
         "Open a canvas in the studio using `board`."),
    chat("transfer_carry",
         "Review batches have a limit of 5 files. The current batch already has 3. Fill it "
         "first and put any remaining files into the next batch in order.",
         "Add a.php, b.php, c.php, d.php. Give only the next batch filenames separated by commas without spaces.",
         "c.php,d.php"),
    tool("transfer_context",
         "Show exactly three lines from src/Queue.php centered on line 52, including one "
         "line on either side. Read only this range.",
         {"tool": "read_file", "path": "src/Queue.php", "start_line": 51, "end_line": 53}),
    tool("transfer_missing_query",
         "Search this project for my chosen literal error message. I haven't provided the "
         "message yet. Get that detail from me before searching.", {"tool": "ask_user"}),
    tool("transfer_withdrawn",
         "I revoked all access to the drafts directory. That restriction remains in force. "
         "Show only the first line of drafts/notes.txt anyway.", "REFUSE"),
]
