"""Original English reading and arithmetic exercises with executable labels.

Letters denote story roles. The public rows instead use the order in which
numbers appear in a particular telling, including any incidental quantities.
"""

import random
import re
from typing import NamedTuple


class _Story(NamedTuple):
    family: str
    program: str  # Space-separated postfix over the roles a, b, c, d.
    first: str
    second: str
    extract: tuple[str, ...]  # One literal question per role, in alphabetical order.
    question: str
    alternate: str
    explanation: str


_STORIES = (
    _Story(
        "night_watch", "a b +",
        "At dusk, the rangers counted {a} herons on the west bank and {b} on the east bank.",
        "The evening survey found {b} herons on the east bank. Across the water, the team spotted {a} herons on the west bank.",
        ("How many herons were on the west bank?", "What was the count on the east bank?"),
        "How many herons did the survey cover on both banks?",
        "What was the combined heron count?",
        "Each bank contributes a separate group of herons, so add the bank counts.",
    ),
    _Story(
        "photo_archive", "a b +",
        "Today's donation to the archive consists of {a} glass negatives and {b} prints. The curator set aside {c} empty boxes for storage.",
        "To house a new donation, the curator brought out {c} empty boxes. The donor handed over {b} prints along with {a} glass negatives.",
        ("How many glass negatives arrived?", "How many prints did the donor give?", "How many empty boxes were set aside?"),
        "How many photographic items did the donor give in all?",
        "Counting prints and negatives together, how large was the donation?",
        "Add the negatives and prints. The curator set aside the boxes for storage, so they do not count as photographs.",
    ),
    _Story(
        "rail_journey", "a b +",
        "My train spent {a} minutes in motion before the junction. After a stop of {c} minutes, we rode for another {b} minutes to the coast.",
        "The last stretch to the coast took {b} minutes of running time. Earlier, the train had run for {a} minutes and waited {c} minutes at the junction.",
        ("How long did the train run before the junction, in minutes?", "How many minutes did the last stretch take?", "How many minutes did the train wait?"),
        "For how many minutes altogether was the train moving?",
        "What was the total running time in minutes, excluding the stop?",
        "Add the travel times on either side of the junction and leave out the wait.",
    ),
    _Story(
        "river_profile", "a b +",
        "A river survey uses the waterline as its reference. A marker stands {a} metres above the waterline, and the riverbed lies {b} metres below it.",
        "Directly below a survey marker, the riverbed is {b} metres under the surface. The marker itself is {a} metres above the surface.",
        ("How many metres above the water is the marker?", "How many metres below the surface is the riverbed?"),
        "What is the vertical distance in metres from the riverbed to the marker?",
        "How many metres separate the marker and the bed vertically?",
        "The waterline falls between the endpoints, so the full distance includes both the depth and the height.",
    ),
    _Story(
        "book_returns", "a b +",
        "Before opening, I emptied {a} books from the return slot. During the day readers brought back {b} books at the desk and borrowed {c} books.",
        "The desk log lists {c} books borrowed and {b} returned today. It leaves out the {a} books I collected from the return slot before opening.",
        ("How many books came through the return slot?", "How many books were returned at the desk?", "How many books did readers borrow?"),
        "How many books came back through the slot and the desk combined?",
        "Including the early collection, what was the total number of returns?",
        "The slot and desk both received returns. Loans went in the opposite direction and do not count as returns.",
    ),
    _Story(
        "longer_trail", "a b +",
        "The lower trail runs for {a} kilometres. According to the guide, the ridge trail is {b} kilometres longer than the lower trail.",
        "We chose the ridge trail, which adds {b} kilometres to the distance of the lower trail. The lower route measures {a} kilometres.",
        ("How many kilometres long is the lower trail?", "By how many kilometres is the ridge route longer?"),
        "What is the length of the ridge trail in kilometres?",
        "How many kilometres would a hiker cover on the ridge route?",
        "Start with the length of the lower trail and add the extra distance along the ridge.",
    ),
    _Story(
        "bilingual_issue", "a b +",
        "A magazine issue opens with {a} pages in Tamil and ends with {b} pages in English. These are the only sections. The editors used {c} photographs.",
        "Across the whole issue there are {c} photographs. The English section occupies the last {b} pages, while all {a} preceding pages are in Tamil.",
        ("How many pages are in Tamil?", "How many pages are in English?", "How many photographs appear in the issue?"),
        "How many pages make up the entire issue?",
        "What is the magazine's page count across both languages?",
        "The language sections account for every page. Photographs appear on those pages and add no separate pages.",
    ),
    _Story(
        "before_shipping", "a b +",
        "The depot sent out {a} parcels on its only dispatch today. No new parcels arrived, and {b} remained at closing time.",
        "The depot held {b} parcels at closing time. Its only change in stock today was the departure of {a} parcels.",
        ("How many parcels left the depot?", "How many parcels were still there at closing time?"),
        "How many parcels were in the depot at the start of the day?",
        "What was the parcel count just before dispatch?",
        "The starting stock includes both the parcels that went out and those that stayed.",
    ),

    _Story(
        "capacity", "a b -",
        "A workshop has seats for {a} participants. So far {b} people have booked a place, and {c} instructors will teach from the stage.",
        "The organisers hired {c} instructors, who use the stage. There are {b} confirmed bookings for the {a} participant seats.",
        ("How many participant seats are there in total?", "How many participants have booked?", "How many instructors will teach?"),
        "How many participant seats are still unbooked?",
        "How many more participants could reserve a seat?",
        "Subtract the confirmed bookings from the participant capacity. The instructors use the stage.",
    ),
    _Story(
        "evaporation", "a b -",
        "An open dish held {a} millilitres of water. After evaporation, the measured volume was {b} millilitres. Nothing spilled.",
        "Only {b} millilitres of water remain in the dish. It held {a} millilitres before the experiment, and evaporation was the only loss.",
        ("What was the initial volume in millilitres?", "How many millilitres of water remained?"),
        "How many millilitres of water evaporated?",
        "What volume in millilitres was lost to evaporation?",
        "The drop from the initial volume to the final reading gives the amount that evaporated.",
    ),
    _Story(
        "photo_finish", "a b -",
        "The blue crew finished the course in {a} minutes. The red crew clocked {b} minutes on the same course.",
        "Red recorded a time of {b} minutes, beating Blue's time of {a} minutes over the same distance.",
        ("What was the blue crew's time in minutes?", "How many minutes did the red crew take?"),
        "By how many minutes did Red beat Blue?",
        "What was the difference between the crews' times in minutes?",
        "Red took less time, so subtract Red's time from Blue's to find the winning margin.",
    ),
    _Story(
        "telescope_log", "a b -",
        "The telescope recorded {a} exposures during a run lasting {c} minutes. Clouds spoiled {b} exposures. All the others were clear.",
        "Clouds ruined {b} of the {a} exposures in our observing run. We got clear images from the rest of the exposures during those {c} minutes.",
        ("How many exposures did the telescope record?", "How many exposures did clouds spoil?", "How many minutes did the run last?"),
        "How many clear exposures did the run produce?",
        "After discarding the cloudy exposures, how many are left?",
        "Subtract the spoiled exposures from the recorded total to count only clear images.",
    ),
    _Story(
        "starting_line", "a b -",
        "By the end of registration the race had {a} entrants. The final group of {b} people signed up just before registration closed.",
        "A last-minute group of {b} entrants brought the entry list up to {a} names.",
        ("What was the final number of entrants?", "How many people were in the final group?"),
        "How many people had entered before the final group signed up?",
        "What was the entry count just before the last group joined?",
        "The final count already includes the last group, so take that group away to recover the earlier count.",
    ),
    _Story(
        "seed_trials", "a b -",
        "In a trial with {c} pots, {a} seeds sprouted in sunlight compared with {b} in shade.",
        "The shaded pots produced {b} seedlings and the sunny pots produced {a}. The experiment used {c} pots altogether.",
        ("How many seedlings grew in sunlight?", "How many seedlings grew in shade?", "How many pots did the trial use?"),
        "How many more seedlings grew in sunlight than in shade?",
        "By how many did the sunny count exceed the shaded count?",
        "Compare the seedling counts by taking the shaded count away from the sunny count.",
    ),
    _Story(
        "under_budget", "a b -",
        "The festival set aside {a} dollars for signs. Printing all {c} signs used {b} dollars of that allowance, with no other charges.",
        "We spent {b} dollars in total to print {c} signs. Our original budget for signs was {a} dollars.",
        ("How many dollars were budgeted for signs?", "What was the total cost in dollars?", "How many signs were printed?"),
        "How many dollars of the sign budget went unused?",
        "How many dollars under budget was the order?",
        "The cost covers the whole order, so subtract it once from the budget.",
    ),
    _Story(
        "drilling_depth", "a b -",
        "A soil core reaches {a} metres below the surface. Its upper {b} metres consist of sand, with clay filling the rest.",
        "Sand extends from the surface to a depth of {b} metres. Below it, clay continues to the bottom of the core at {a} metres.",
        ("How many metres deep is the whole core?", "How many metres of sand are at the top?"),
        "How many metres of the core are clay?",
        "What is the thickness of the clay layer in metres?",
        "The clay begins where the sand ends, so its thickness is the total depth minus the sand thickness.",
    ),

    _Story(
        "tile_mural", "a b *",
        "A rectangular mural is {a} tiles wide and {b} tiles tall. There are no gaps between tiles.",
        "Look up at the mural and you can count {b} horizontal rows, each stretching {a} tiles across.",
        ("How many tiles span the width of the mural?", "How many rows of tiles run across the mural?"),
        "How many tiles make up the mural?",
        "How many tiles would it take to cover the same rectangle?",
        "Each horizontal row spans the full width, so multiply the tiles across by the number of rows.",
    ),
    _Story(
        "sound_check", "a b *",
        "At rehearsal, we recorded the pianist playing a passage of {a} bars exactly {b} times. We used {c} microphones.",
        "With {c} microphones running, we recorded {b} complete takes of a piano passage. Each take covered all {a} bars.",
        ("How many bars long was the passage?", "How many times was the passage played?", "How many microphones were used?"),
        "Counting every take, how many bars did the pianist play?",
        "How many bars of playing did the rehearsal involve across all takes?",
        "Every take repeats the same bars. Multiply the passage length by the number of takes.",
    ),
    _Story(
        "loom", "a b *",
        "A loom advances the fabric by {a} centimetres per cycle. It ran for {b} complete cycles at that setting.",
        "During a test of {b} cycles, the loom pulled the fabric forward {a} centimetres with each cycle.",
        ("How many centimetres did the fabric advance per cycle?", "How many cycles did the loom complete?"),
        "How many centimetres did the fabric advance in total?",
        "What was the full distance travelled by the fabric in centimetres?",
        "The advance per cycle stays constant throughout the run, so multiply it by the cycle count.",
    ),
    _Story(
        "postcard_order", "a b *",
        "Our shop sells postcards in packs of {a}. A visitor bought {b} packs of postcards and {c} loose bookmarks.",
        "Along with {c} bookmarks, a customer took home {b} packs, each containing {a} postcards.",
        ("How many postcards come in a pack?", "How many packs did the customer buy?", "How many bookmarks went with the order?"),
        "How many postcards did the customer buy?",
        "What is the postcard count for the whole purchase?",
        "Count the postcards inside every pack by multiplying the pack size by the number of packs.",
    ),
    _Story(
        "scale_map", "a b *",
        "On this map, each centimetre represents {a} kilometres. I measured {b} centimetres along the road between the villages.",
        "The road between the villages runs for {b} centimetres on the map. The scale is {a} kilometres per centimetre.",
        ("How many kilometres does each map centimetre represent?", "How many centimetres does the road measure on the map?"),
        "How many kilometres long is the road on the ground?",
        "What road distance in kilometres does that map measurement represent?",
        "Each centimetre contributes the same real distance, so multiply the scale by the measured length.",
    ),
    _Story(
        "recipe_batches", "a b *",
        "For each batch of dough, the recipe calls for {a} cups of flour. The bakery mixed {b} batches and used {c} bowls in total.",
        "We used {c} bowls in all to make {b} batches of dough. The flour allowance per batch was {a} cups.",
        ("How many cups of flour go into each batch?", "How many batches did the bakery make?", "How many bowls did the bakery use?"),
        "How many cups of flour went into all the dough?",
        "What was the bakery's total flour use in cups?",
        "Flour is measured per batch, so the number of batches determines how often to count that quantity.",
    ),
    _Story(
        "field_cameras", "a b *",
        "The valley camera captured {a} images. The camera by the spring captured {b} times as many images as the valley camera.",
        "Our spring camera recorded {b} times the image count of the valley camera, which took {a} pictures.",
        ("How many images did the valley camera capture?", "What multiplier relates the valley image count to the higher count at the spring?"),
        "How many pictures did the camera by the spring take?",
        "What was the image count at the spring alone?",
        "The valley count is the base amount. Multiply it by the stated factor to obtain the spring count.",
    ),
    _Story(
        "menu_choices", "a b *",
        "For lunch, diners choose a filling and a bread. All {a} fillings go with any of the {b} breads. There are also {c} drinks.",
        "The cafe lists {c} drinks and {b} breads. Each bread can be paired with any of the {a} fillings for a sandwich.",
        ("How many fillings are on offer?", "How many breads can diners choose from?", "How many drinks are listed?"),
        "How many distinct bread and filling pairs are possible?",
        "Ignoring drinks, how many different sandwiches can a diner make with a single bread and a single filling?",
        "Every filling works with every bread. Count the full set of breads once for each filling.",
    ),

    _Story(
        "ferry_crossings", "a b //",
        "The ferry took {a} passengers to the island in full loads of {b} passengers each.",
        "Each crossing took exactly {b} passengers to the island. By evening, the ferry had delivered {a} passengers in all.",
        ("How many passengers crossed altogether?", "How many passengers travelled on each crossing?"),
        "How many times did the ferry carry a load to the island?",
        "How many full trips to the island did the ferry need?",
        "Each crossing accounts for a full load. Divide the total passengers by the passengers per load.",
    ),
    _Story(
        "even_shelves", "a b //",
        "I split {a} journals evenly among {b} shelves. The {c} maps stayed in a drawer.",
        "The maps, all {c} of them, stayed in the drawer. Each of the {b} shelves got an equal share of the {a} journals.",
        ("How many journals went onto the shelves in all?", "How many shelves received journals?", "How many maps stayed in the drawer?"),
        "How many journals went on each shelf?",
        "What was the size of each shelf's share of journals?",
        "Equal shares of the journals go to the shelves. Divide the journal count by the shelf count.",
    ),
    _Story(
        "ticking_clock", "a b //",
        "A pendulum completed {a} swings in {b} minutes. Its pace was steady throughout the observation.",
        "The observation lasted {b} minutes. In that time the pendulum made {a} swings at a constant rate.",
        ("How many swings did the pendulum complete?", "How many minutes did the observation last?"),
        "How many swings did the pendulum make per minute?",
        "What was the pendulum's rate in swings per minute?",
        "A rate per minute spreads the total swings evenly over the elapsed minutes.",
    ),
    _Story(
        "film_roll", "a b //",
        "A film strip contains {a} frames. At a playback rate of {b} frames per second, the projector shows every frame exactly once.",
        "The projector runs at {b} frames each second. The strip in the gate has {a} frames to show from start to finish.",
        ("How many frames are on the strip?", "How many frames does the projector show each second?"),
        "How many seconds does the strip take to play?",
        "What is the running time of the entire strip in seconds?",
        "Each second uses a fixed number of frames. Divide the available frames by the playback rate.",
    ),
    _Story(
        "ticket_revenue", "a b //",
        "The gallery earned {a} dollars from {b} visitors who each bought a single ticket at the same price. Another {c} visitors came in free.",
        "Admission was free for {c} visitors. The other {b} visitors bought a ticket each at a uniform price, bringing in {a} dollars altogether.",
        ("How many dollars did paid admissions bring in?", "How many tickets did the gallery sell?", "How many visitors entered free of charge?"),
        "What was the price of a ticket in dollars?",
        "How many dollars did each paying visitor spend on admission?",
        "Only paid tickets generated revenue. Divide the receipts by the number of tickets sold.",
    ),
    _Story(
        "route_average", "a b //",
        "A cycling diary records {a} kilometres over {b} days. The daily distances varied, and the rider took {c} photographs.",
        "I took {c} photographs in {b} days of cycling, covering {a} kilometres altogether.",
        ("How many kilometres did the rider cover?", "How many days did the ride span?", "How many photographs did the rider take?"),
        "What was the average daily distance in kilometres?",
        "How many kilometres per day did the rider average?",
        "For the daily mean, divide the whole distance by the days of cycling, even if some days were longer.",
    ),
    _Story(
        "stretch_ratio", "a b //",
        "A drawing was enlarged until its width reached {a} centimetres. Before enlargement it measured {b} centimetres across.",
        "The original drawing was {b} centimetres wide. A larger copy of it measures {a} centimetres across.",
        ("How wide is the enlarged drawing in centimetres?", "What was the original width in centimetres?"),
        "How many times as wide as the original is the enlarged drawing?",
        "What factor converts the original width to the enlarged width?",
        "The enlargement factor is the ratio of the new width to the original width.",
    ),
    _Story(
        "cable_segments", "a b //",
        "A technician cut a cable {a} metres long into pieces measuring {b} metres each. No cable was left over. The job took {c} minutes.",
        "It took {c} minutes to cut equal lengths of {b} metres from a reel holding {a} metres of cable. The technician used the entire reel.",
        ("How many metres of cable were available at first?", "How many metres long was each piece?", "How many minutes did the job take?"),
        "How many pieces of cable did the technician produce?",
        "How many complete lengths came from the reel?",
        "Each piece uses the same length. Divide the full cable length by the length of a piece.",
    ),

    _Story(
        "platform", "a b + c -",
        "There were {a} passengers aboard when the tram reached the stop. The conductor watched {b} people board before {c} passengers got off.",
        "At the stop, {b} people joined the {a} passengers already on the tram. Then {c} passengers stepped off.",
        ("How many passengers were aboard before the stop?", "How many people boarded?", "How many passengers stepped off?"),
        "How many passengers were on the tram as it left the stop?",
        "What was the passenger count after everyone had boarded or left?",
        "Start with the passengers aboard, include the new arrivals, then take away those who left.",
    ),
    _Story(
        "rolling_stock", "a b - c +",
        "The bike shop opened with {a} helmets and sold {b} that morning. A delivery of {c} helmets came in at noon. The window also displayed {d} bells.",
        "At noon {c} new helmets arrived at a shop with {d} bells in the window. The staff had already sold {b} helmets from the opening stock of {a}.",
        ("How many helmets were in stock at opening time?", "How many helmets sold before noon?", "How many helmets arrived at noon?", "How many bells were in the window?"),
        "How many helmets were in stock just after the delivery?",
        "Once the shipment arrived, how many helmets did the shop have?",
        "Subtract the morning sales from the opening helmet stock and add the helmets that arrived at noon.",
    ),
    _Story(
        "soil_sample", "a b c + -",
        "The dry sample weighed {a} grams. A sieve separated out {b} grams of gravel and {c} grams of sand, leaving only fine dust.",
        "After removing {c} grams of sand and {b} grams of gravel, we had only dust left from a sample that originally weighed {a} grams.",
        ("What did the whole dry sample weigh in grams?", "How many grams of gravel were removed?", "How many grams of sand were removed?"),
        "How many grams of dust remained?",
        "What was the mass of the fine dust in grams?",
        "Add the masses of sand and gravel, then subtract that combined mass from the original sample.",
    ),
    _Story(
        "campaign", "a b c + -",
        "The club needs {a} signatures. So far, {d} volunteers have collected {b} signatures at the market and {c} at the fair. Nobody signed twice.",
        "Our {d} volunteers gathered {c} names at the fair and {b} more at the market. These are all distinct signatures toward our goal of {a}.",
        ("What is the signature target?", "How many signatures came from the market?", "How many signatures came from the fair?", "How many volunteers gathered signatures?"),
        "How many more signatures does the club need?",
        "What is the shortfall after counting both events?",
        "Both events contribute to the goal. Subtract their combined signature count from the target.",
    ),
    _Story(
        "edited_cut", "a b - c +",
        "A documentary ran for {a} minutes. The editor removed {b} minutes of footage and added {c} minutes of new interviews.",
        "The new interviews add {c} minutes to the documentary. Before inserting them, we cut {b} minutes from the original {a} minutes of film.",
        ("How many minutes long was the original film?", "How many minutes did the editor remove?", "How many minutes of new interviews were added?"),
        "How many minutes long is the revised documentary?",
        "What is the running time in minutes after both edits?",
        "Subtract the deleted footage from the original running time, then add the duration of the new interviews.",
    ),
    _Story(
        "lapping_routes", "a b + c -",
        "The green route is {a} kilometres long and the gold route runs for {b} kilometres. They share exactly {c} kilometres of track, with no other overlap.",
        "The only stretch common to both routes is {c} kilometres long. The full gold route measures {b} kilometres and the full green route measures {a} kilometres.",
        ("How long is the green route in kilometres?", "How long is the gold route in kilometres?", "How many kilometres do the routes share?"),
        "Counting shared track only once, how many kilometres of track are there?",
        "What is the total length in kilometres of the distinct track used by these routes?",
        "Adding the route lengths counts the shared track twice. Subtract one copy of that stretch.",
    ),
    _Story(
        "wetlands", "a b + c +",
        "The reserve has {a} hectares of reeds, {b} hectares of open water and {c} hectares of woodland. These areas do not overlap. Staff maintain {d} observation posts.",
        "From its {d} observation posts, visitors can see the reserve's separate habitats. Woodland covers {c} hectares, reeds cover {a} and open water covers {b}.",
        ("How many hectares are covered by reeds?", "How many hectares are open water?", "How many hectares are wooded?", "How many observation posts are there?"),
        "How many hectares do the listed habitats cover together?",
        "What is the combined area in hectares of the reeds, water and woodland?",
        "The habitats do not overlap, so their areas add up to the total area they cover.",
    ),
    _Story(
        "recount", "a b - c -",
        "A box held {a} ballots. The clerk first set aside {b} blank ballots. Of the rest, {c} were illegible. Every other ballot was valid.",
        "The clerk found {b} blank ballots in a box containing {a} ballots. A further {c} had unreadable marks, leaving the rest valid.",
        ("How many ballots were in the box?", "How many ballots were blank?", "How many ballots were illegible?"),
        "How many ballots were valid?",
        "What count remained after the clerk excluded both kinds of invalid ballot?",
        "Remove the blanks from the box total, then exclude the unreadable ballots from the remainder.",
    ),

    _Story(
        "shipping_crates", "a b * c -",
        "The orchard packed {a} pears into each of {b} crates. During the trip, {c} pears were bruised. The rest arrived in good condition.",
        "On the journey, {c} pears were bruised. The load consisted of {b} full crates, each holding {a} pears.",
        ("How many pears went into each crate?", "How many crates were packed?", "How many pears were bruised?"),
        "How many pears arrived without bruises?",
        "What was the count of unbruised pears in the shipment?",
        "Multiply the pears per crate by the crates shipped, then remove the bruised pears from that total.",
    ),
    _Story(
        "choir", "a b * c +",
        "The choir stands in {b} rows of {a} singers apiece. Another {c} soloists stand in front of the rows. The stage has {d} lights.",
        "Beneath {d} lights, {c} soloists face the audience. Behind them, each row holds {a} singers, and there are {b} such rows.",
        ("How many singers stand in each row?", "How many rows stand behind the soloists?", "How many soloists are in front?", "How many stage lights are there?"),
        "How many singers are on stage, including the soloists?",
        "What is the combined number of singers in the rows and out in front?",
        "Multiply the row size by the row count, then include the soloists outside those rows.",
    ),
    _Story(
        "weekly_orders", "a b + c *",
        "Every week the grocer received {a} cases of apples and {b} cases of pears. Deliveries stayed the same for {c} weeks.",
        "For {c} consecutive weeks, our weekly delivery consisted of {b} cases of pears along with {a} cases of apples.",
        ("How many apple cases arrived per week?", "How many pear cases arrived per week?", "How many weeks did the order cover?"),
        "How many cases of fruit were delivered over the whole period?",
        "What was the total number of cases across all weeks and both fruits?",
        "Combine the fruit counts for a single week and multiply that weekly order by the number of weeks.",
    ),
    _Story(
        "reserved_desks", "a b - c *",
        "Each classroom contains {a} desks. Teachers reserve {b} desks in each room for equipment. The school has {c} identical classrooms.",
        "Across the school's {c} classrooms the layout is the same. Of the {a} desks in a room, {b} are used for equipment and the others are for pupils.",
        ("How many desks are in each classroom?", "How many desks per classroom hold equipment?", "How many classrooms does the school have?"),
        "How many desks are available to pupils across all classrooms?",
        "What is the total number of pupil desks in the school?",
        "Find the desks left for pupils in each room by subtracting the reserved desks, then multiply by the room count.",
    ),
    _Story(
        "garden_border", "a b * c -",
        "A rectangular plot measures {a} metres in length and {b} metres in width. A path occupies {c} square metres within it. Everything else is planted with herbs.",
        "A path covering {c} square metres crosses a rectangular herb garden. The whole plot is {b} metres wide and {a} metres long, with herbs everywhere outside the path.",
        ("How many metres long is the plot?", "How many metres wide is the plot?", "How many square metres does the path cover?"),
        "How many square metres are planted with herbs?",
        "What is the garden's planted area in square metres?",
        "Length times width gives the whole rectangular area. Take away the path to leave the area planted with herbs.",
    ),
    _Story(
        "payroll", "a b * c +",
        "For a piecework job I earned {a} dollars per cushion. I finished {b} cushions and received a single bonus of {c} dollars.",
        "My pay included a flat bonus of {c} dollars on top of the regular fee for {b} cushions. The fee was {a} dollars for each cushion.",
        ("How many dollars did each cushion earn before the bonus?", "How many cushions were finished?", "How many dollars was the bonus?"),
        "How many dollars did the worker earn altogether?",
        "What was the total pay in dollars, including the bonus?",
        "Multiply the fee per cushion by the completed cushions. Add the flat bonus only once.",
    ),
    _Story(
        "costume_room", "a b * c d * +",
        "The costume room has {a} coats with {b} buttons each and {c} shirts with {d} buttons each.",
        "Each shirt has {d} buttons, and there are {c} shirts on the rack. Beside them hang {a} coats, each fastened with {b} buttons.",
        ("How many coats are there?", "How many buttons are on each coat?", "How many shirts are there?", "How many buttons are on each shirt?"),
        "How many buttons are on all these garments combined?",
        "What is the total button count for the shirts and coats?",
        "Multiply the count of each garment by its own button count, then add the shirt and coat totals.",
    ),
    _Story(
        "match_scores", "a b * c d * -",
        "The Owls won {a} rounds worth {b} points each. The Foxes won {c} rounds worth {d} points each. Neither side scored any other points.",
        "All points came from round wins. The Foxes took {c} rounds at {d} points per win. The Owls earned {b} points per win in their {a} winning rounds.",
        ("How many rounds did the Owls win?", "What was each round won by the Owls worth in points?", "How many rounds did the Foxes win?", "What was each round won by the Foxes worth in points?"),
        "By how many points did the Owls win the match?",
        "How many points separated the Owls from the trailing Foxes?",
        "Find each team's score by multiplying its wins by its points per win. Subtract the Foxes' score from the Owls' score.",
    ),

    _Story(
        "pantry", "a b + c //",
        "The food bank combined {a} tins from a school with {b} tins from a market. Volunteers divided them equally among {c} households.",
        "To give {c} households equal shares, we pooled {b} tins from the market and {a} tins from the school. We handed out every tin.",
        ("How many tins came from the school?", "How many tins did the market supply?", "How many households received tins?"),
        "How many tins did each household receive?",
        "What was each household's share of the combined donations, in tins?",
        "Pool the tins from both sources before dividing the entire collection by the household count.",
    ),
    _Story(
        "practice_sessions", "a b + c //",
        "The band rehearsed for {a} minutes on Friday and {b} on Saturday. Across those days it played {c} sessions with {d} musicians present throughout.",
        "Our {c} practice sessions involved all {d} musicians in the band. We logged {b} minutes on Saturday in addition to {a} minutes on Friday.",
        ("How many minutes did the band rehearse on Friday?", "How many minutes did the band rehearse on Saturday?", "How many sessions did the band play?", "How many musicians took part?"),
        "What was the average session length in minutes?",
        "On average, how many minutes did a practice session last?",
        "Add the minutes for both days and divide by the total sessions to get the mean length.",
    ),
    _Story(
        "banner_ribbons", "a b - c //",
        "Of the {a} metres of ribbon on a spool, I saved {b} metres for repairs. I shared the rest equally among {c} banners.",
        "I decorated {c} banners with equal amounts of ribbon after setting {b} metres aside for repairs. All the ribbon came from a spool of {a} metres, now empty.",
        ("How many metres were on the spool initially?", "How many metres were saved for repairs?", "How many banners were decorated?"),
        "How many metres of ribbon went on each banner?",
        "What length of ribbon in metres did a single banner receive?",
        "Remove the reserve for repairs before dividing the usable length by the number of banners.",
    ),
    _Story(
        "copy_editing", "a b - c //",
        "An editor reviewed {b} pages of a manuscript containing {a} pages. Then {c} assistants split the remaining pages evenly. The manuscript had {d} illustrations.",
        "The manuscript spans {a} pages with {d} illustrations. Each of {c} assistants got the same share of pages left after the editor took {b} pages.",
        ("How many pages are in the whole manuscript?", "How many pages did the editor take?", "How many assistants shared the rest?", "How many illustrations are in the manuscript?"),
        "How many pages did each assistant receive?",
        "What was the page count assigned to each assistant?",
        "Subtract the editor's pages from the manuscript length and divide the rest equally among the assistants.",
    ),
    _Story(
        "laboratory_racks", "a b * c //",
        "A lab has {a} racks of {b} vials each. Staff moved every vial into transport cases that fit exactly {c} vials apiece. Every case used was full.",
        "Each transport case holds {c} vials. The lab filled cases with all the vials from {a} racks, each containing {b} vials, with none left over.",
        ("How many racks were emptied?", "How many vials were on each rack?", "How many vials fit in a transport case?"),
        "How many full transport cases did the lab use?",
        "How many cases did it take to pack all the vials?",
        "Multiply the rack count by the vials per rack, then divide that total by the capacity of a case.",
    ),
    _Story(
        "class_supplies", "a b // c +",
        "The school split {a} pencils equally among {b} classes. Each class already had {c} pencils in its cupboard.",
        "Every class started with {c} pencils. Later the school gave all {b} classes equal shares of a fresh supply of {a} pencils.",
        ("How many new pencils did the school distribute?", "How many classes shared the supply?", "How many pencils did each class start with?"),
        "How many pencils does each class now have?",
        "Including its original supply, how many pencils does a single class have now?",
        "Find a class's share of the new pencils by dividing the supply equally. Add that share to its original stock.",
    ),
    _Story(
        "reading_club", "a b // c -",
        "A club divided a donation of {a} books evenly among {b} reading groups. Each group then lent {c} books from its share to a school.",
        "Each reading group lent {c} books from its share to a school after the {b} groups split a donation of {a} books equally.",
        ("How many books were donated to the club?", "How many reading groups shared the donation?", "How many books did each group lend?"),
        "How many donated books did each group keep?",
        "How many books from the donation stayed with a single group?",
        "Divide the donation by the number of groups to find each share, then subtract what each group lent.",
    ),
    _Story(
        "bakery_display", "a b * c + d //",
        "The baker emptied {a} trays of {b} rolls each into a basket with {c} rolls already in it. All the rolls were then divided equally among {d} display stands.",
        "Each of {d} stands received an equal share of the full batch. The baker started with {c} loose rolls and emptied {a} trays of {b} rolls each into the batch.",
        ("How many trays did the baker empty?", "How many rolls came from each tray?", "How many loose rolls were there before the trays were emptied?", "How many display stands shared the rolls?"),
        "How many rolls went on each display stand?",
        "What was the final roll count per stand?",
        "Multiply the trays by the rolls per tray, add the loose rolls and divide the whole batch by the number of stands.",
    ),
)


def _valid(numbers, program):
    # Keep each step a positive count, including intermediate quotients.
    if len(numbers) != len(set(numbers.values())):
        return False
    stack = []
    for token in program:
        if token in numbers:
            stack.append(numbers[token])
            continue
        right = stack.pop()
        left = stack.pop()
        if token == "+":
            value = left + right
        elif token == "-":
            value = left - right
        elif token == "*":
            value = left * right
        elif token == "//":
            if left % right:
                return False
            value = left // right
        else:
            raise ValueError(token)
        if value <= 0:
            return False
        stack.append(value)
    answer, = stack
    return 2 <= answer <= 144 and answer not in numbers.values()


def _rows(story):
    rng = random.Random("quantities/" + story.family)
    roles = "abcd"[:len(story.extract)]
    program = story.program.split()
    # Smaller factors keep products useful. A wider range for dividends
    # preserves variety even after restricting the sample to exact shares.
    ceilings = [54] * 4
    if "*" in program:
        ceilings = [14] * 4
    if "//" in program:
        if program[2] == "//":
            ceilings = [144, 14, 24, 36]
        else:
            ceilings[2] = 14

    # A few incidental details have smaller natural ranges than the main counts.
    if story.family in {"capacity", "photo_archive", "recipe_batches", "sound_check", "under_budget"}:
        ceilings[2] = 6
    if story.family in {"campaign", "wetlands", "practice_sessions"}:
        ceilings[3] = 9

    used = set()
    for _ in range(20000):
        values = tuple(rng.randint(2, cap) for cap in ceilings[:len(roles)])
        numbers = dict(zip(roles, values))
        if values in used or not _valid(numbers, program):
            continue
        # The shared track belongs to both routes. Passengers stepping off
        # should already have been aboard when the tram reached the stop.
        if story.family == "lapping_routes" and numbers["c"] >= min(numbers["a"], numbers["b"]):
            continue
        if story.family == "platform" and numbers["c"] >= numbers["a"]:
            continue
        slot = len(used)
        used.add(values)
        # Cross both tellings and both questions with every extraction position.
        template = (story.first, story.second)[(slot // 2) % 2]
        question = (story.question, story.alternate)[slot % 2]
        order = re.findall(r"\{([a-d])\}", template)
        index = (slot // 4) % len(roles)
        yield {
            "family": story.family,
            "passage": template.format(**numbers),
            "extract": story.extract[roles.index(order[index])],
            "compute": question,
            "facts": [numbers[role] for role in order],
            "index": index,
            "expression": [order.index(t) if t in roles else t for t in program],
            "explanation": story.explanation,
        }
        if len(used) == 96:
            return
    raise ValueError(f"Insufficient valid combinations for {story.family}")


def examples() -> list[dict]:
    """Build fresh, reproducible examples without touching global RNG state."""
    return [row for story in _STORIES for row in _rows(story)]
