"""Original, self-contained code exercises for supervised tuning.

Each split is authored separately. Holdouts require a different operation or
combination of operations, rather than changing constants in training prompts.
"""

from textwrap import dedent, indent


def _javascript(signature: str, task: str, body: str) -> tuple[str, str]:
    prompt = f"Return only one fenced javascript code block. Define {signature}. {task}"
    statements = indent(dedent(body).strip(), "  ")
    return prompt, f"```javascript\nfunction {signature} {{\n{statements}\n}}\n```"


def _blender(task: str, body: str) -> tuple[str, str]:
    prompt = (
        "Return only one fenced python code block. In Blender Python, define "
        "configure(scene, obj) using bpy as needed. It receives a scene and a "
        f"linked cube mesh object. {task} Do not render."
    )
    statements = indent(dedent(body).strip(), "    ")
    return prompt, f"```python\nimport bpy\n\ndef configure(scene, obj):\n{statements}\n```"


_JS_TRAIN = (
    # Arithmetic and boundaries
    ("wrapIndex(i, size)", "Wrap an integer index into [0, size) for positive integer size. Handle negatives.",
     "return ((i % size) + size) % size;"),
    ("pageCount(total, limit)", "Return pages needed for total items, or 0 for a nonpositive limit. Inputs are nonnegative integers.",
     "return limit > 0 ? Math.ceil(total / limit) : 0;"),
    ("taxCents(cents, rate)", "Return the tax on nonnegative cents at a percentage rate, rounded to whole cents with Math.round.",
     "return Math.round(cents * rate / 100);"),
    ("inBand(x, a, b)", "Test whether x is between the two numbers, inclusive. Endpoints can be reversed.",
     "return x >= Math.min(a, b) && x <= Math.max(a, b);"),

    # Text transformations
    ("initials(name)", "Return uppercase initials from whitespace-separated ASCII words. Ignore extra whitespace.",
     r"return name.trim().split(/\s+/).map(word => word.slice(0, 1).toUpperCase()).join('');"),
    ("stripPrefix(text, prefix)", "Drop exactly one literal prefix if present. Do not use regex.",
     "return text.startsWith(prefix) ? text.slice(prefix.length) : text;"),
    ("reversePoints(text)", "Reverse a string by Unicode code points, keeping surrogate pairs together.",
     "return Array.from(text).reverse().join('');"),
    ("maskCode(code)", "Replace all but the final four ASCII characters with asterisks. Preserve shorter codes.",
     "return code.slice(-4).padStart(code.length, '*');"),

    # Scans with local state
    ("firstDip(nums)", "Return the first index whose number is smaller than its predecessor, or -1. Use a loop.", """
        for (let i = 1; i < nums.length; i++) {
          if (nums[i] < nums[i - 1]) return i;
        }
        return -1;
    """),
    ("runningTotals(nums)", "Return a new array of inclusive prefix sums in one pass.", """
        let total = 0;
        return nums.map(n => {
          total += n;
          return total;
        });
    """),
    ("longestTrue(flags)", "Return the length of the longest consecutive true run in a boolean array. Use constant extra space.", """
        let run = 0, best = 0;
        for (const flag of flags) {
          run = flag ? run + 1 : 0;
          best = Math.max(best, run);
        }
        return best;
    """),
    ("lastMatch(items, test)", "Return the last item passing test(item), or null. Stop at the first match from the right.", """
        for (let i = items.length - 1; i >= 0; i--) {
          if (test(items[i])) return items[i];
        }
        return null;
    """),

    # Set membership
    ("missingTags(tags, known)", "Return each unknown string once in first-seen order. Both inputs are arrays. Use Set.", """
        const seen = new Set(known);
        return [...new Set(tags)].filter(tag => !seen.has(tag));
    """),
    ("allDistinct(items)", "Return whether an array has no duplicates under Set equality.",
     "return new Set(items).size === items.length;"),
    ("hasOverlap(left, right)", "Test if two arrays have a common element using Set. Avoid nested searches.", """
        const members = new Set(left);
        return right.some(value => members.has(value));
    """),
    ("lastCopies(items)", "Keep the last occurrence of each string in order of those occurrences. Leave the array unchanged.",
     "return [...new Set([...items].reverse())].reverse();"),

    # Keyed collections
    ("tickCounts(ticks)", "Build a Map of tick values to counts in a single pass.", """
        const counts = new Map();
        for (const tick of ticks) counts.set(tick, (counts.get(tick) ?? 0) + 1);
        return counts;
    """),
    ("firstById(rows)", "Build a Map from id to the first row with that id. Preserve row references.", """
        const byId = new Map();
        for (const row of rows) {
          if (!byId.has(row.id)) byId.set(row.id, row);
        }
        return byId;
    """),
    ("bucketWords(words)", "Group ASCII strings by length into a Map of arrays. Preserve input order in each bucket.", """
        const buckets = new Map();
        for (const word of words) {
          if (!buckets.has(word.length)) buckets.set(word.length, []);
          buckets.get(word.length).push(word);
        }
        return buckets;
    """),
    ("mapKeysForValue(table, target)", "Given a Map, return keys whose values strictly equal target, in iteration order.", """
        const keys = [];
        for (const [key, value] of table) {
          if (value === target) keys.push(key);
        }
        return keys;
    """),

    # Ordering and selection
    ("orderScores(rows)", "Return a shallow copy sorted by numeric score descending, then numeric id ascending.",
     "return [...rows].sort((a, b) => b.score - a.score || a.id - b.id);"),
    ("medianValue(nums)", "Return the numeric median, averaging the middle pair for even length. Return null when empty. Do not mutate.", """
        if (!nums.length) return null;
        const sorted = [...nums].sort((a, b) => a - b);
        const mid = Math.floor(sorted.length / 2);
        return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
    """),
    ("shortestWord(words)", "Return the first shortest ASCII word, or null for no words. Do not sort.", """
        let best = null;
        for (const word of words) {
          if (best === null || word.length < best.length) best = word;
        }
        return best;
    """),
    ("isAscending(nums)", "Test strict ascending order using every. Empty and single-element arrays pass.",
     "return nums.every((n, i) => i === 0 || n > nums[i - 1]);"),

    # Own enumerable string properties
    ("dropNulls(record)", "Return a new object omitting only null-valued own enumerable string keys. Preserve undefined.",
     "return Object.fromEntries(Object.entries(record).filter(([, value]) => value !== null));"),
    ("renameKeys(record, prefix)", "Copy own enumerable string properties to a new object with prefix prepended to every key.",
     "return Object.fromEntries(Object.entries(record).map(([k, v]) => [prefix + k, v]));"),
    ("readOwn(record, key, fallback)", "Read key only if it is an own property. Use fallback for an absent key, preserving explicit undefined.",
     "return Object.prototype.hasOwnProperty.call(record, key) ? record[key] : fallback;"),
    ("enabledNames(flags)", "Return sorted own enumerable string keys whose values are exactly true. Use default sort.",
     "return Object.keys(flags).filter(key => flags[key] === true).sort();"),

    # Sequence generation
    ("countdown(n)", "Return integers n through 1 descending for a nonnegative integer n. Use Array.from.",
     "return Array.from({ length: n }, (_, i) => n - i);"),
    ("multiplesBelow(step, stop)", "Return positive multiples of step strictly below stop in increasing order. Assume small positive integers.", """
        const result = [];
        for (let n = step; n < stop; n += step) result.push(n);
        return result;
    """),
    ("pairsAround(items)", "Return a new array of consecutive overlapping pairs. Do not wrap around.",
     "return items.slice(1).map((value, i) => [items[i], value]);"),
    ("repeatEach(items, times)", "Return a new sequence with each item repeated consecutively the specified number of times. Assume times is a nonnegative integer.",
     "return items.flatMap(item => Array(times).fill(item));"),

    # Array editing
    ("moveFirst(items)", "Return a new array with its first item moved to the end. Handle empty input. Do not mutate.",
     "return items.slice(1).concat(items.slice(0, 1));"),
    ("removeAt(items, index)", "Return a copy omitting the zero-based integer index. Ignore out-of-range indices, including negatives.",
     "return items.filter((_, i) => i !== index);"),
    ("zipShort(a, b)", "Zip two arrays into pairs, stopping at the shorter length.",
     "return a.slice(0, b.length).map((item, i) => [item, b[i]]);"),
    ("swapEnds(items)", "Return a shallow copy with the first and last items exchanged. Handle empty arrays.", """
        const copy = items.slice();
        const last = copy.length - 1;
        if (last > 0) [copy[0], copy[last]] = [copy[last], copy[0]];
        return copy;
    """),

    # Grids
    ("rowSums(grid)", "Sum each row of a numeric grid into a new array. Empty rows sum to 0.",
     "return grid.map(row => row.reduce((sum, n) => sum + n, 0));"),
    ("transposeGrid(grid)", "Transpose a rectangular matrix. Return [] for an empty grid. Leave input unchanged.",
     "return grid.length ? grid[0].map((_, i) => grid.map(row => row[i])) : [];"),
    ("mainDiagonal(grid)", "Return the top-left to bottom-right diagonal of a square matrix.",
     "return grid.map((row, i) => row[i]);"),
    ("zeroGrid(rows, cols)", "Create a rows by cols zero matrix with independent rows. Dimensions are nonnegative integers.",
     "return Array.from({ length: rows }, () => Array(cols).fill(0));"),

    # Pattern handling
    ("decimalRuns(text)", "Extract runs of ASCII digits as strings, preserving leading zeros. Return [] if none.",
     r"return text.match(/[0-9]+/g) ?? [];"),
    ("isHexByte(text)", "Test for exactly two ASCII hexadecimal digits, either case. Use a regular expression.",
     "return /^[a-f0-9]{2}$/i.test(text);"),
    ("normalizeBreaks(text)", "Convert CRLF and lone CR line endings to LF. Keep existing LF.",
     r"return text.replace(/\r\n?/g, '\n');"),
    ("dashWords(text)", "Lowercase ASCII text and collapse runs of whitespace or underscores into a single dash. Drop those separators at both ends.",
     r"return text.toLowerCase().split(/[\s_]+/).filter(Boolean).join('-');"),

    # UTC dates and durations
    ("utcDayKey(date)", "Return YYYY-MM-DD for a valid Date in UTC within years 0001 through 9999.",
     "return date.toISOString().slice(0, 10);"),
    ("isUtcWeekend(date)", "Return true only for Saturday or Sunday in UTC. Do not convert to local time.", """
        const day = date.getUTCDay();
        return day === 0 || day === 6;
    """),
    ("nextUtcDay(date)", "Return a new Date one calendar day later in UTC, preserving the time of day.", """
        const next = new Date(date.getTime());
        next.setUTCDate(next.getUTCDate() + 1);
        return next;
    """),
    ("clockText(seconds)", "Format a nonnegative whole second count as total minutes and two-digit seconds, separated by a colon.",
     "return Math.floor(seconds / 60) + ':' + String(seconds % 60).padStart(2, '0');"),

    # Numeric aggregation
    ("sumFinite(values)", "Sum only finite numbers from a mixed array. Do not coerce strings.",
     "return values.reduce((sum, v) => Number.isFinite(v) ? sum + v : sum, 0);"),
    ("dotProduct(a, b)", "Calculate the dot product of equal-length numeric arrays. Return 0 for empty inputs.",
     "return a.reduce((sum, x, i) => sum + x * b[i], 0);"),
    ("averagePositive(nums)", "Average only positive numbers, returning null if there are none.", """
        const positive = nums.filter(n => n > 0);
        return positive.length ? positive.reduce((a, b) => a + b, 0) / positive.length : null;
    """),
    ("span(nums)", "Return maximum minus minimum for a nonempty array of finite numbers. Avoid spreading long arrays.", """
        let low = nums[0], high = nums[0];
        for (const n of nums) {
          low = Math.min(low, n);
          high = Math.max(high, n);
        }
        return high - low;
    """),

    # Splitting and packing
    ("batchList(items, size)", "Split an array into consecutive batches with a possible short last batch. Throw RangeError for invalid or nonpositive integer size.", """
        if (!Number.isInteger(size) || size <= 0) throw new RangeError('Invalid size');
        const batches = [];
        for (let i = 0; i < items.length; i += size) batches.push(items.slice(i, i + size));
        return batches;
    """),
    ("cutOnce(text, sep)", "Split at the first occurrence of nonempty literal sep. Return [text, ''] if absent.", """
        const i = text.indexOf(sep);
        return i < 0 ? [text, ''] : [text.slice(0, i), text.slice(i + sep.length)];
    """),
    ("byParity(nums)", "Split integers into [evens, odds] preserving input order within each group. Handle negatives.", """
        const even = [], odd = [];
        for (const n of nums) (n % 2 === 0 ? even : odd).push(n);
        return [even, odd];
    """),
    ("compactRuns(items)", "Collapse only adjacent duplicate strings. Return a new array.",
     "return items.filter((item, i) => i === 0 || item !== items[i - 1]);"),

    # Records
    ("cartTotal(lines)", "Sum price times quantity over an array of records. Both fields are numbers. Use reduce.",
     "return lines.reduce((total, line) => total + line.price * line.quantity, 0);"),
    ("activeIds(rows)", "Return ids of records with active strictly true, preserving order.",
     "return rows.filter(row => row.active === true).map(row => row.id);"),
    ("labelOf(user)", "Return user.profile.label, defaulting to 'Guest' if any part is nullish. Keep an empty label.",
     "return user?.profile?.label ?? 'Guest';"),
    ("bumpStock(rows, id)", "Increment numeric stock on every row with matching id by strict equality. Reuse unchanged rows. Never mutate inputs.",
     "return rows.map(row => row.id === id ? { ...row, stock: row.stock + 1 } : row);"),

    # Higher-order functions and closures
    ("makeStepper(start, step)", "Return a function yielding start on its first call and adding step on each later call. Use numeric inputs.", """
        let current = start;
        return () => {
          const value = current;
          current += step;
          return value;
        };
    """),
    ("applyChain(value, steps)", "Pass value through an array of unary functions from left to right. An empty chain returns value.",
     "return steps.reduce((v, fn) => fn(v), value);"),
    ("takeWhile(items, test)", "Copy the longest prefix passing test(item). Stop calling test on the first failure.", """
        let i = 0;
        while (i < items.length && test(items[i])) i++;
        return items.slice(0, i);
    """),
    ("offsetBy(delta)", "Return a unary function adding the numeric delta to its numeric argument.",
     "return value => value + delta;"),
)


_JS_VALID = (
    ("gapIndices(nums, limit)", "Return indices i > 0 where the absolute difference from the previous number exceeds limit. Use one pass.", """
        const indices = [];
        for (let i = 1; i < nums.length; i++) {
          if (Math.abs(nums[i] - nums[i - 1]) > limit) indices.push(i);
        }
        return indices;
    """),
    ("publicLabels(rows)", "Return distinct trimmed nonempty labels from records where hidden is false. Keep first-seen order. Labels are strings.", """
        const labels = new Set();
        for (const row of rows) {
          const label = row.label.trim();
          if (row.hidden === false && label) labels.add(label);
        }
        return [...labels];
    """),
    ("sumByOwner(rows)", "Build a Map of owner to summed numeric amount. Support owner keys like '__proto__'.", """
        const totals = new Map();
        for (const { owner, amount } of rows) {
          totals.set(owner, (totals.get(owner) ?? 0) + amount);
        }
        return totals;
    """),
    ("firstColumnMax(grid)", "Return the largest first-column number, skipping empty rows. Return null if no values exist.", """
        let max = null;
        for (const row of grid) {
          if (row.length && (max === null || row[0] > max)) max = row[0];
        }
        return max;
    """),
    ("titleTokens(text)", "Uppercase just the first letter of each whitespace-separated ASCII word. Join with single spaces. Trim ends.",
     r"return text.trim().split(/\s+/).map(w => w.charAt(0).toUpperCase() + w.slice(1)).join(' ');"),
    ("nearestHour(date)", "Round a valid Date to the nearest UTC hour, ties forward. Return a new Date.",
     "return new Date(Math.round(date.getTime() / 3600000) * 3600000);"),
    ("chooseCheapest(items, budget)", "Return the first lowest-price item within budget, or null. Prices are numeric. Avoid sorting.", """
        let pick = null;
        for (const item of items) {
          if (item.price <= budget && (!pick || item.price < pick.price)) pick = item;
        }
        return pick;
    """),
    ("countUntil(items, stop)", "Count items before the first one passing stop(item), or all if none pass. Stop early.", """
        for (let i = 0; i < items.length; i++) {
          if (stop(items[i])) return i;
        }
        return items.length;
    """),
)


_BLENDER_TRAIN = (
    # Position and size
    ("Place the cube at local coordinates (2, -3, 1).", "obj.location = (2, -3, 1)"),
    ("Raise the object by 0.75 along its parent-space Z axis.", "obj.location.z += 0.75"),
    ("Double the current scale on X and Y only.", """
        obj.scale.x *= 2
        obj.scale.y *= 2
    """),
    ("Set the object's dimensions to 4 by 2 by 1 Blender units.", "obj.dimensions = (4, 2, 1)"),

    # Rotation
    ("Use XYZ Euler mode and set only the Z angle to 30 degrees.", """
        from math import radians
        obj.rotation_mode = 'XYZ'
        obj.rotation_euler.z = radians(30)
    """),
    ("Set the identity rotation in quaternion mode.", """
        obj.rotation_mode = 'QUATERNION'
        obj.rotation_quaternion = (1, 0, 0, 0)
    """),
    ("Use XYZ Euler mode with a 90 degree X rotation and zero other angles.", """
        from math import pi
        obj.rotation_mode = 'XYZ'
        obj.rotation_euler = (pi / 2, 0, 0)
    """),
    ("Set delta location to (0, 1, 0) and delta scale to half on every axis.", """
        obj.delta_location = (0, 1, 0)
        obj.delta_scale = (0.5, 0.5, 0.5)
    """),

    # Transform locks and selection
    ("Lock location on X and Z, leaving Y unlocked.", "obj.lock_location = (True, False, True)"),
    ("Lock all scale axes and unlock every location axis.", """
        obj.lock_scale = (True, True, True)
        obj.lock_location = (False, False, False)
    """),
    ("Lock only Y among the three rotation axes.", "obj.lock_rotation = (False, True, False)"),
    ("Prevent selection of the cube and show its name.", """
        obj.hide_select = True
        obj.show_name = True
    """),

    # Viewport and visibility
    ("Display the object as wireframe in front of other objects.", """
        obj.display_type = 'WIRE'
        obj.show_in_front = True
    """),
    ("Display the object using sphere bounds.", """
        obj.display_type = 'BOUNDS'
        obj.display_bounds_type = 'SPHERE'
    """),
    ("Set the object viewport RGBA to (0.2, 0.6, 0.9, 1) and show axes.", """
        obj.color = (0.2, 0.6, 0.9, 1)
        obj.show_axis = True
    """),
    ("Exclude the cube from rendering and enable it in viewports.", """
        obj.hide_render = True
        obj.hide_viewport = False
    """),

    # Timeline
    ("Set playback from frame 5 to 95 with a frame step of 3.", """
        scene.frame_start = 5
        scene.frame_end = 95
        scene.frame_step = 3
    """),
    ("Set the frame rate to exactly 25 frames per second.", """
        scene.render.fps = 25
        scene.render.fps_base = 1.0
    """),
    ("Add a timeline marker named Cut at frame 42.", "scene.timeline_markers.new('Cut', frame=42)"),
    ("Enable the preview range with endpoints 12 and 48.", """
        scene.use_preview_range = True
        scene.frame_preview_start = 12
        scene.frame_preview_end = 48
    """),

    # Output settings
    ("Configure 1280 by 720 output at 50 percent scale.", """
        scene.render.resolution_x = 1280
        scene.render.resolution_y = 720
        scene.render.resolution_percentage = 50
    """),
    ("Choose PNG output with RGBA channels and transparent film.", """
        scene.render.image_settings.file_format = 'PNG'
        scene.render.image_settings.color_mode = 'RGBA'
        scene.render.film_transparent = True
    """),
    ("Set JPEG output at quality 87.", """
        settings = scene.render.image_settings
        settings.file_format = 'JPEG'
        settings.quality = 87
    """),
    ("Set square pixels and enable automatic file extensions.", """
        scene.render.pixel_aspect_x = 1
        scene.render.pixel_aspect_y = 1
        scene.render.use_file_extension = True
    """),

    # Materials
    ("Append a new material named Clay with diffuse RGBA (0.7, 0.3, 0.1, 1).", """
        mat = bpy.data.materials.new('Clay')
        mat.diffuse_color = (0.7, 0.3, 0.1, 1)
        obj.data.materials.append(mat)
    """),
    ("Clear material slots and assign a single new material named Chalk.", """
        obj.data.materials.clear()
        obj.data.materials.append(bpy.data.materials.new('Chalk'))
    """),
    ("Append a material named Moss, reusing it if present. Avoid duplicate assignments.", """
        mat = bpy.data.materials.get('Moss') or bpy.data.materials.new('Moss')
        if mat.name not in obj.data.materials:
            obj.data.materials.append(mat)
    """),
    ("Append a new material called Trim and assign only upward-facing local faces to that slot.", """
        mesh = obj.data
        if not mesh.materials:
            mesh.materials.append(None)
        mesh.materials.append(bpy.data.materials.new('Trim'))
        slot = len(mesh.materials) - 1
        for face in mesh.polygons:
            if face.normal.z > 0.9:
                face.material_index = slot
    """),

    # Geometry modifiers
    ("Add a bevel modifier named Edge with width 0.08 and 3 segments.", """
        bevel = obj.modifiers.new('Edge', 'BEVEL')
        bevel.width = 0.08
        bevel.segments = 3
    """),
    ("Add a subdivision surface modifier named Smooth at viewport level 1 and render level 3.", """
        mod = obj.modifiers.new('Smooth', 'SUBSURF')
        mod.levels = 1
        mod.render_levels = 3
    """),
    ("Add a Solidify modifier named Shell with thickness 0.12 and offset zero.", """
        shell = obj.modifiers.new('Shell', 'SOLIDIFY')
        shell.thickness = 0.12
        shell.offset = 0
    """),
    ("Add an Array modifier named Row for five copies with relative offset (0, 1.2, 0).", """
        array = obj.modifiers.new('Row', 'ARRAY')
        array.count = 5
        array.use_relative_offset = True
        array.relative_offset_displace = (0, 1.2, 0)
    """),

    # Constraints
    ("Constrain the object's minimum world Z location to 0 using Limit Location.", """
        limit = obj.constraints.new('LIMIT_LOCATION')
        limit.owner_space = 'WORLD'
        limit.use_min_z = True
        limit.min_z = 0
    """),
    ("Add a Limit Scale constraint with maximum X scale 2.", """
        limit = obj.constraints.new('LIMIT_SCALE')
        limit.use_max_x = True
        limit.max_x = 2
    """),
    ("If there is a scene camera, add a Copy Location constraint targeting it with influence 0.25.", """
        if scene.camera is not None:
            copy = obj.constraints.new('COPY_LOCATION')
            copy.target = scene.camera
            copy.influence = 0.25
    """),
    ("Mute all existing constraints on the cube without removing them.", """
        for constraint in obj.constraints:
            constraint.mute = True
    """),

    # Mesh data
    ("Enable smooth shading on all mesh polygons without operators.", """
        for face in obj.data.polygons:
            face.use_smooth = True
        obj.data.update()
    """),
    ("Move only vertices above local Z zero up by 0.5 in mesh space. Assume Object Mode.", """
        for vertex in obj.data.vertices:
            if vertex.co.z > 0:
                vertex.co.z += 0.5
        obj.data.update()
    """),
    ("Mark all mesh edges as UV seams.", """
        for edge in obj.data.edges:
            edge.use_seam = True
        obj.data.update()
    """),
    ("Ensure the mesh has a UV layer named Detail, preserving any existing one.", """
        layers = obj.data.uv_layers
        if layers.get('Detail') is None:
            layers.new(name='Detail')
    """),

    # Vertex groups and shape keys
    ("Create a vertex group named Left with weight 1 for negative local X vertices only. Assume Object Mode.", """
        group = obj.vertex_groups.new(name='Left')
        indices = [v.index for v in obj.data.vertices if v.co.x < 0]
        group.add(indices, 1.0, 'REPLACE')
    """),
    ("Assign every vertex weight 0.35 in a new group named Fade. Assume Object Mode.", """
        group = obj.vertex_groups.new(name='Fade')
        group.add(list(range(len(obj.data.vertices))), 0.35, 'REPLACE')
    """),
    ("If a vertex group called Pin exists, lock its weights. Do not create one.", """
        group = obj.vertex_groups.get('Pin')
        if group is not None:
            group.lock_weight = True
    """),
    ("Ensure a basis shape key exists, then add a new unmixed shape key named Pose.", """
        if obj.data.shape_keys is None:
            obj.shape_key_add(name='Basis', from_mix=False)
        obj.shape_key_add(name='Pose', from_mix=False)
    """),

    # Parenting, duplication and links
    ("Create an empty called Pivot at the origin in the scene root and parent the cube to it.", """
        pivot = bpy.data.objects.new('Pivot', None)
        scene.collection.objects.link(pivot)
        obj.parent = pivot
    """),
    ("Unparent the cube while retaining its world matrix. Assume no constraints or shear.", """
        world = obj.matrix_world.copy()
        obj.parent = None
        obj.matrix_world = world
    """),
    ("Create a linked object copy sharing the mesh, offset it by 3 on parent-space X, and link it to the scene root.", """
        duplicate = obj.copy()
        duplicate.location.x += 3
        scene.collection.objects.link(duplicate)
    """),
    ("Create a new child collection named Props under the scene root and also link the cube to it. Preserve existing links.", """
        props = bpy.data.collections.new('Props')
        scene.collection.children.link(props)
        props.objects.link(obj)
    """),

    # Keyframes and custom properties
    ("Insert a location keyframe for the cube at frame 7.", "obj.keyframe_insert(data_path='location', frame=7)"),
    ("Key only the X scale at 1 on frame 1 and 2 on frame 21.", """
        for frame, scale in ((1, 1.0), (21, 2.0)):
            obj.scale.x = scale
            obj.keyframe_insert(data_path='scale', index=0, frame=frame)
    """),
    ("Set custom property category on the cube to 'prop' and store its vertex count as vertex_total.", """
        obj['category'] = 'prop'
        obj['vertex_total'] = len(obj.data.vertices)
    """),
    ("Increment the cube's integer custom property visits, treating an absent value as zero.", "obj['visits'] = obj.get('visits', 0) + 1"),

    # Lighting and world
    ("Create a point light named Key with energy 450 at (3, 1, 4) in the scene root.", """
        light = bpy.data.lights.new('Key', 'POINT')
        light.energy = 450
        key = bpy.data.objects.new('Key', light)
        key.location = (3, 1, 4)
        scene.collection.objects.link(key)
    """),
    ("Add a square area light named Fill of size 6 at (0, 0, 8) to the scene root.", """
        light = bpy.data.lights.new('Fill', 'AREA')
        light.shape = 'SQUARE'
        light.size = 6
        fill = bpy.data.objects.new('Fill', light)
        fill.location = (0, 0, 8)
        scene.collection.objects.link(fill)
    """),
    ("Create a world named Studio and assign it to the scene.", "scene.world = bpy.data.worlds.new('Studio')"),
    ("For every sun light in the scene, set its energy to 2.5. Leave other light types unchanged.", """
        for item in scene.objects:
            if item.type == 'LIGHT' and item.data.type == 'SUN':
                item.data.energy = 2.5
    """),

    # Cameras
    ("Create and link a new camera named Top at (0, 0, 10) looking straight down. Make it the scene camera.", """
        camera = bpy.data.objects.new('Top', bpy.data.cameras.new('Top'))
        camera.location = (0, 0, 10)
        scene.collection.objects.link(camera)
        scene.camera = camera
    """),
    ("If a scene camera exists, enable orthographic projection with scale 8.", """
        if scene.camera:
            scene.camera.data.type = 'ORTHO'
            scene.camera.data.ortho_scale = 8
    """),
    ("Set the scene camera lens to 55 mm and clip range to 0.2 through 500 if a camera exists.", """
        if scene.camera:
            camera = scene.camera.data
            camera.lens = 55
            camera.clip_start = 0.2
            camera.clip_end = 500
    """),
    ("If the scene has a camera, enable its depth of field and set the cube as focus object.", """
        if scene.camera:
            dof = scene.camera.data.dof
            dof.use_dof = True
            dof.focus_object = obj
    """),

    # Data management, scene units and cursor
    ("Name the object Crate and its mesh CrateMesh.", """
        obj.name = 'Crate'
        obj.data.name = 'CrateMesh'
    """),
    ("Set metric scene units with centimeters as the length display.", """
        scene.unit_settings.system = 'METRIC'
        scene.unit_settings.length_unit = 'CENTIMETERS'
    """),
    ("Move the 3D cursor to the cube's world-space origin, including any parent transform.", "scene.cursor.location = obj.matrix_world.translation"),
    ("Make the cube's mesh single-user only when its mesh has multiple users.", """
        if obj.data.users > 1:
            obj.data = obj.data.copy()
    """),
)


_BLENDER_VALID = (
    ("Set local Y to -4 and lock only that location axis.", """
        obj.location.y = -4
        obj.lock_location = (False, True, False)
    """),
    ("Add a marker named Exit at the scene's last frame and place the playhead there.", """
        scene.timeline_markers.new('Exit', frame=scene.frame_end)
        scene.frame_set(scene.frame_end)
    """),
    ("Set an 800 by 800 output at full resolution with transparent film.", """
        scene.render.resolution_x = 800
        scene.render.resolution_y = 800
        scene.render.resolution_percentage = 100
        scene.render.film_transparent = True
    """),
    ("Append a new Mirror modifier named AcrossY with only its Y axis enabled.", """
        mirror = obj.modifiers.new('AcrossY', 'MIRROR')
        mirror.use_axis = (False, True, False)
    """),
    ("Store the number of quads in the cube's custom property quad_count.", """
        obj['quad_count'] = sum(len(face.vertices) == 4 for face in obj.data.polygons)
    """),
    ("Create an independent object and mesh copy named Backup in the scene root. Hide the copy from rendering.", """
        copy = obj.copy()
        copy.data = obj.data.copy()
        copy.name = 'Backup'
        copy.hide_render = True
        scene.collection.objects.link(copy)
    """),
    ("Add a Track To constraint to the scene camera targeting the cube, using negative Z for tracking and Y for up. Skip if absent.", """
        if scene.camera:
            track = scene.camera.constraints.new('TRACK_TO')
            track.target = obj
            track.track_axis = 'TRACK_NEGATIVE_Z'
            track.up_axis = 'UP_Y'
    """),
    ("Create a new vertex group named Back containing only vertices with negative local Y at weight 0.8. Assume Object Mode.", """
        group = obj.vertex_groups.new(name='Back')
        indices = [v.index for v in obj.data.vertices if v.co.y < 0]
        group.add(indices, 0.8, 'REPLACE')
    """),
)


def examples(domain: str, split: str) -> list[tuple[str, str]]:
    """Return fresh prompt and fenced-answer pairs in a stable order."""
    if split not in ('train', 'valid'):
        raise ValueError(f'Unknown split: {split}')
    if domain == 'javascript':
        rows = _JS_TRAIN if split == 'train' else _JS_VALID
        return [_javascript(*row) for row in rows]
    if domain == 'blender':
        tasks = _BLENDER_TRAIN if split == 'train' else _BLENDER_VALID
        return [_blender(*row) for row in tasks]
    raise ValueError(f'Unknown domain: {domain}')
