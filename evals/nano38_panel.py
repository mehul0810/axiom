"""Independent reading, reasoning and missing-evidence questions for Nano 3.8."""
import re

from evals import nano36_panel as protocol, reading_cases


def pairs():
    """Mark four candidate spans per story. Never show the annotations to a model."""
    stories = []
    mark = re.compile(r"\[([A-Za-z]+)\]")

    def add(text, question, answer, other, followup=None):
        choices = tuple(mark.findall(text))
        passage = mark.sub(r"\1", text)
        exchange = {answer: other, other: answer}
        changed = passage if followup else mark.sub(lambda m: exchange.get(m[1], m[1]), text)
        stories.append((skill, passage, question, answer, changed, followup or question, other, choices))

    skill = "literal"
    add("Before closing the bookshop, Rosa straightened the [maps] by the door. She packed the [comics] "
        "in wooden crates and left the [postcards] and [magazines] on display.",
        "What did Rosa pack in crates?", "comics", "maps", "What did Rosa straighten?")
    add("Our inn served [cider] with supper. At breakfast the children had [milk] and the adults "
        "drank [coffee]. We ordered a pot of [tea] for the train.",
        "What did the adults drink at breakfast?", "coffee", "milk",
        "What did the children drink at breakfast?")
    add("My aunt grew up in [Salem] but went to school in [Boston]. She opened a shop in "
        "[Portland] and later moved to [Hartford] to retire.",
        "Where did my aunt retire?", "Hartford", "Boston", "Where did my aunt attend school?")
    add("On the oak carving, a [rabbit] hides beneath a [squirrel] with an acorn. A [mouse] "
        "peers out of a hole and a [mole] digs beside it.",
        "Which animal is digging?", "mole", "mouse", "Which animal looks out of a hole?")
    add("We found a [rope] and a [hammer] beneath the floorboards. Dad took a [saw] from "
        "his bag and borrowed a [chisel] from the builder.",
        "Which tool did Dad take out of his bag?", "saw", "chisel",
        "Which tool did Dad borrow?")
    add("The town decided to restore the [theatre] this year. Plans for the [stadium] and "
        "[library] are on hold until the [museum] reopens.",
        "Which building did the town decide to restore this year?", "theatre", "museum")
    add("For her street mural, Liv painted a [tiger] on the water tank and a [leopard] on the gate. "
        "A [lion] and a [zebra] filled the back wall.",
        "Which animal did Liv paint on the water tank?", "tiger", "leopard")
    add("I nearly chose the [striped] scarf, but bought the [plain] one instead. The [spotted] "
        "scarf and the [checked] one cost twice as much.",
        "Which scarf did I buy?", "plain", "striped")
    add("The editor assigned the sports column to [Asha] and the news page to [Zack]. "
        "Only [Ruth] was asked to interview the mayor. [Brett] would take photographs.",
        "Who was asked to interview the mayor?", "Ruth", "Asha")
    add("We inspected the fresh catches of [tuna] and [cod] at the docks. The captain sent "
        "the [herring] to market and kept the [salmon] for the crew.",
        "Which fish did the captain keep for the crew?", "salmon", "herring")

    skill = "relation"
    add("A [robin] visits the apple tree and a [crow] visits the cherry tree. A [jay] visits the "
        "plum tree and a [sparrow] prefers the pear tree. The cherry tree shades the shed and the plum tree shades the well.",
        "Which bird visits the tree shading the well?", "jay", "crow",
        "Which bird visits the tree shading the shed?")
    add("Our twins ride the [chestnut] and [brown] ponies. Marta rides the [grey] pony and "
        "Stefan rides the [black] one. Marta is the twins' coach and Stefan is their cousin.",
        "What colour pony does the twins' cousin ride?", "black", "grey",
        "What colour pony does their coach ride?")
    add("The [acacia] is beside the bike rack, the [elm] by the hedge, the [cedar] next to "
        "the fountain and the [oak] outside reception. Lee waited by the bike rack while I waited by the fountain.",
        "Which tree was Lee waiting beside?", "acacia", "cedar", "Which tree did I wait beside?")
    add("The dentist's office has a [scarlet] door. The optician chose [gold] for hers, the "
        "architect chose [ivory] and the tailor chose [teal]. I booked a dental checkup and Dad arranged a suit fitting.",
        "What colour door should I look for?", "scarlet", "teal",
        "What colour door should Dad look for?")
    add("The [peanuts] arrived from the valley, the [pumpkins] from the hills, the [onions] from "
        "the coast and the [figs] from the island. The island delivery was late. The one from the valley was early.",
        "Which goods arrived late?", "figs", "peanuts", "Which goods arrived early?")
    add("On our noticeboard, the [astronomy] club lists the attic, [fencing] the gym, "
        "[chess] the canteen and [drama] the stage as their meeting places. The gym alone has a sprung floor.",
        "Which club meets in the room with a sprung floor?", "fencing", "chess")
    add("The north lane leads to [Quinton] and the south lane to [Wickham]. "
        "The east lane reaches [Marlow] and the west lane reaches [Henley]. We followed the south lane to its end.",
        "Which town did we reach?", "Wickham", "Quinton")
    add("Bicycles bearing a [sun] belong to the hotel and those marked with a [heart] to the hostel. "
        "The college uses a [star] and the station uses a [moon]. We rented ours from the college.",
        "What symbol was on our bicycles?", "star", "heart")
    add("Last winter [Isla] ran the bakery, [Joy] ran the laundry, [Iris] ran the cafe and "
        "[Clara] ran the nursery. My first employer was the woman who ran the nursery that winter.",
        "Who was my first employer?", "Clara", "Isla")
    add("The jazz festival in [Lyon] starts in May. The events in [Nice], [Paris] and [Lille] "
        "begin in June, July and August respectively. Our band is booked for the May festival.",
        "Where will our band play?", "Lyon", "Lille")

    skill = "temporal"
    add("Of four ferries, [Dawn] docked just before [Dusk]. The [Swan] docked after both, "
        "while the [Gull] had tied up before any of them.",
        "Which ferry docked first?", "Gull", "Swan", "Which ferry docked last?")
    add("We headed to the [glacier] straight after visiting the [lake]. Our only other outings "
        "were a visit to the [forest] on arrival day and the [canyon] on departure day. Each outing took a full day.",
        "Which place did we visit third?", "glacier", "canyon",
        "Which place did we visit immediately after our third outing?")
    add("Four chefs cooked in turn. [Rex] used the kitchen straight after [Lana]. "
        "The first to cook was [Bea] and the last was [Theo].",
        "Who cooked second?", "Lana", "Theo", "Who cooked straight after the third chef?")
    add("Of the four windows in our cottage, we replaced the [kitchen] window after the [study] "
        "window but before the [bedroom] one. We had already replaced the [bathroom] window before those three.",
        "Which room got the second new window?", "study", "kitchen",
        "Which room got the third new window?")
    add("I photographed the [waterfall] on my return from the [cliffs]. "
        "I had started at the [dunes] and finished at the [caves], visiting each of the four sites just once.",
        "Which site did I visit third?", "waterfall", "cliffs", "Which site did I visit second?")
    add("At the show we exhibited four crafts in succession. The [pottery] display followed the "
        "[quilting] display immediately. The [woodwork] display was over before either began. The [knitting] display closed the show.",
        "Which craft was exhibited first?", "woodwork", "pottery")
    add("We served just four kinds of pie in separate rounds. The [plum] pie followed the [walnut] pie "
        "and preceded the [quince] pie. We had opened with the [lemon] pie.",
        "Which flavour came last?", "quince", "walnut")
    add("Four newsroom staff members spoke once each. The [photographer] spoke after the [illustrator] and before the "
        "[editor]. The [writer] spoke before the other three.",
        "Who spoke first?", "writer", "photographer")
    add("At the flower show the [daisies] were judged immediately before the [irises]. "
        "The [poppies] were judged last and the [roses] first. Those were the only four entries.",
        "Which flowers were judged second?", "daisies", "roses")
    add("Three guests arrived at the lodge before lunch. [Juno] came just after [Alex] and "
        "just before [Niles]. The fourth guest, [Vera], came at dusk.",
        "Who arrived earliest?", "Alex", "Juno")

    skill = "inference"
    add("Each box has a single flavour of sweets. The [orange] box weighs twelve ounces, the [lime] "
        "box six, the [vanilla] box eight and the [mint] box three. We wrap boxes under four ounces and double pack those over ten.",
        "Which flavour needs double packing?", "orange", "mint", "Which flavour needs wrapping?")
    add("A porter charges four coins per bag. [Harry] has eight coins, [Abel] has three, "
        "[Luisa] has five and [Gus] has seven. Each traveller pays separately.",
        "Who cannot pay for even one bag?", "Abel", "Harry", "Who can pay for exactly two bags?")
    add("My new stamps show a [castle] on blue paper and a [horse] on green paper. "
        "A [boat] also appears on blue paper and a [mill] on green. Only the first two stamps are square.",
        "What is on the blue stamp that is not square?", "boat", "castle",
        "What is on the square blue stamp?")
    add("A trip to [Fairfax] takes forty minutes. It takes thirty minutes to [Weston], "
        "twenty to [Ashford] and fifty to [Yeovil]. I must leave at noon.",
        "Which town can I reach by twenty past twelve?", "Ashford", "Weston",
        "Which town would I reach at exactly half past twelve?")
    add("Four quilts hang in a row. Their patterns show [circles], [diamonds], [waves] and "
        "[squares], in that order. The first two are for sale. Only the second and third are hand sewn.",
        "Which pattern is on the hand sewn quilt for sale?", "diamonds", "waves",
        "Which pattern is on the hand sewn quilt that is not for sale?")
    add("To play in our match you need a bat and a cap. Of [Drew], [Leo], [Faye] and [Zara], "
        "only the last two have bats. Only the first and last have caps.",
        "Who has both items needed to play?", "Zara", "Faye")
    add("The mail cart takes parcels weighing up to six kilos with no glass inside. "
        "Our [clock] weighs eight kilos, the [model] five, the [statue] seven and the [puppet] four. Only the second parcel contains glass.",
        "Which item may go by mail cart?", "puppet", "model")
    add("The [rafts] carry eight people each, the [dinghies] carry four, the [launches] thirty and "
        "the [barges] fifty. We need to seat six people together with as few empty seats as possible.",
        "Which vessels should we hire?", "rafts", "dinghies")
    add("Of the four bags of grain, the [barley] and [wheat] have been weighed. The [corn] and "
        "[oats] still await weighing. In the order listed, only the first and third bags have been sealed.",
        "Which grain has been weighed but left unsealed?", "wheat", "oats")
    add("The bags of [peas], [grapes], [beans] and [pears] cost seven, four, six and eight coins "
        "respectively. I have ten coins and must set aside four for my bus ticket.",
        "Which bag would use all the money left for shopping?", "beans", "peas")
    return stories


def rows():
    """Keep question order and templates comparable to the earlier independent panels."""
    result = []
    stories = pairs()
    for crossover in (False, True):
        for i, entry in enumerate(stories):
            first = (i % 10 in protocol._FIRST[i // 10]) != crossover
            style = "question_first" if first else "passage_first"
            template = protocol._STYLES[style]
            for row, q in zip(reading_cases.pair(entry), (entry[2], entry[5]), strict=True):
                row.update(style=style, prompt=template.format(question=q, passage=row["passage"]),
                           control=template.format(question=q, passage=""))
                result.append(row)
    return result

# Half the distractors retain the answer in a different role. Balance this
# independently of whether the fact or the question comes first.
_EVIDENCE = (
    ("Two travel writers visited the desert camp. Each wrote a short piece about a different topic.",
     "Jo wrote about scorpions.", "Anya wrote about scorpions.",
     "What topic did Jo write about?", "scorpions"),
    ("My cousin makes furniture in the old mill. His most recent project was a rocking chair.",
     "He built it from ash.", "He sold it last week.",
     "What wood did he use for the rocking chair?", "ash"),
    ("We had a free afternoon in the capital. Near the palace we stopped for a drink.",
     "I ordered lemonade.", "I paid for the drinks.",
     "What drink did I order?", "lemonade"),
    ("Several families share an allotment near the railway. Each tends a separate plot.",
     "Rosa tends the corner plot.", "Rosa tends the central plot.",
     "Who tends the corner plot?", "Rosa"),

    ("Our school has three practice rooms. The one downstairs has a broken window.",
     "A trumpet was left by the broken window.", "A drum was left by the upstairs door.",
     "Which instrument was left in the downstairs room?", "trumpet"),
    ("We tried two laundries during our stay. A different person served us at each.",
     "Leon served us at the first laundry.", "Leon served us at the second laundry.",
     "Who served us at the first laundry?", "Leon"),
    ("Our group attended a talk about country life. The speaker brought pictures of her home.",
     "She grew up in Wales.", "She studied engineering.",
     "Where did the speaker grow up?", "Wales"),
    ("A new train service links several seaside towns. The earliest train leaves before dawn.",
     "The earliest train goes to Hastings.", "A later train goes to Hastings.",
     "Where does the earliest train go?", "Hastings"),

    ("A visiting dancer gave a lesson to each class. Both lessons lasted an hour.",
     "She taught tango to the juniors.", "She taught tango to the seniors.",
     "What dance did the junior class learn?", "tango"),
    ("Two distant islands began exchanging goods last year. Cargo ships now sail every month.",
     "The southern island exports salt.", "The northern island exports salt.",
     "What does the southern island export?", "salt"),
    ("Our host left a basket on the steps. A note inside told us where to meet.",
     "The note said to meet at the pier.", "The note was written in pencil.",
     "Where were we to meet our host?", "pier"),
    ("Sana kept a notebook about her journey. The return trip took much longer than expected.",
     "A landslide caused the delay.", "She arrived after midnight.",
     "What delayed Sana on the way back?", "landslide"),

    ("We knit scarves for a winter sale. The first customer bought two.",
     "Her scarves were pink.", "She paid in cash.",
     "What colour were the scarves bought by the first customer?", "pink"),
    ("A boy and his sister took part in the town races. They competed in different events.",
     "His sister won a medal.", "The races drew a crowd.",
     "What prize did the girl win?", "medal"),
    ("The local orchestra hired several new musicians. Only the youngest of them joined in July.",
     "The July recruit plays bassoon.", "The oldest new recruit plays bassoon.",
     "Which instrument does the youngest recruit play?", "bassoon"),
    ("The baker prepares separate batches for two village shops. I deliver both before work.",
     "The shop near the river gets rolls.", "The shop on the hill gets rolls.",
     "What do I deliver to the riverside shop?", "rolls"),

    ("Our village maintains several footpaths. The one through the marsh was recently repaired.",
     "The marsh path reopened in April.", "The woodland path reopened in April.",
     "When did the marsh path reopen?", "April"),
    ("A guide joined our tour at the city gates. She was carrying a bag with her initials on it.",
     "Her name was Bianca.", "She held up an umbrella.",
     "What was the guide's name?", "Bianca"),
    ("Both park entrances were busy when we arrived. People had formed long queues.",
     "A magician entertained the queue at the east entrance.", "A magician entertained the queue at the west entrance.",
     "Which performer entertained people at the east entrance?", "magician"),
    ("The mountain climbers could take only one more piece of equipment. They voted on what to bring.",
     "They chose binoculars.", "They voted by raising their hands.",
     "What equipment did the climbers choose?", "binoculars"),

    ("A chef visited our classroom one morning. He showed us how to make bread.",
     "He mixed pumpkin seeds into the dough.", "He sliced a loaf for us.",
     "Which seeds did the chef add to the dough?", "pumpkin"),
    ("Each side of the town clock carries an inscription. A different language appears on each side.",
     "The eastern inscription is in Latin.", "The northern inscription is in Latin.",
     "What language appears on the eastern side?", "Latin"),
    ("My neighbours have two boats of different lengths. The longer one needs repairs.",
     "The damaged boat is named Hazel.", "The shorter boat is named Hazel.",
     "What is the longer boat called?", "Hazel"),
    ("The visiting artist brought a roll of drawings. We unrolled the first one together.",
     "It showed a lighthouse.", "The paper tore at one corner.",
     "What building did the first drawing show?", "lighthouse"),

    ("A parcel for the headteacher arrived during lunch. The address label was hard to read.",
     "The parcel was posted in Cardiff.", "The label had a stain.",
     "In which city was the parcel posted?", "Cardiff"),
    ("We tried to identify the calls of birds outside our tent. There were several distinct sounds.",
     "A cuckoo called at sunrise.", "A cuckoo called at sunset.",
     "Which bird called at sunrise?", "cuckoo"),
    ("A pair of dressmakers worked in adjoining shops. They shared the cost of delivery.",
     "The older dressmaker ordered silk.", "The younger dressmaker ordered silk.",
     "Which fabric did the older dressmaker order?", "silk"),
    ("Each child at the workshop built a toy. Ken took his home in a cardboard box.",
     "Ken had built a rocket.", "Ken decorated his box with stickers.",
     "What toy did Ken build?", "rocket"),

    ("There are several seats in the new garden. A cherry tree shades the longest one.",
     "The seat under the tree is made of stone.", "The shortest seat is made of stone.",
     "What material was used for the longest seat?", "stone"),
    ("Two clubs booked the community centre for their annual dinners. They ate on different evenings.",
     "The swimmers came on Friday.", "The runners came on Friday.",
     "Which day did the swimmers come?", "Friday"),
    ("My uncle collects old coins. Yesterday he showed me his latest find.",
     "The coin came from Peru.", "He keeps it in a drawer.",
     "Which country did the latest coin come from?", "Peru"),
    ("On a tour of the film studio we saw a costume being made. It included a tall hat.",
     "The costume was for a wizard.", "The hat had a wide brim.",
     "Which character would wear the costume?", "wizard"),

    ("A mechanic examined the bicycle I use for deliveries. One part had to be replaced.",
     "The mechanic replaced the chain.", "The mechanic finished at noon.",
     "Which part did the mechanic replace?", "chain"),
    ("The ferry company has a new waiting room. Someone put a large poster inside it.",
     "The poster advertised a circus.", "The poster fell down overnight.",
     "What did the poster advertise?", "circus"),
    ("The hotel has two courtyards. Only the smaller courtyard is open to visitors.",
     "A statue stands in the open courtyard.", "A statue stands in the larger courtyard.",
     "What stands in the smaller courtyard?", "statue"),
    ("Two graduates talked about their plans. Both hope to continue their studies overseas.",
     "Ari hopes to study history.", "Bess hopes to study history.",
     "Which subject does Ari hope to study?", "history"),

    ("The grocer keeps two kinds of dried fruit in separate drawers. The top drawer is stuck.",
     "The stuck drawer holds dates.", "The lower drawer holds dates.",
     "Which dried fruit is in the top drawer?", "dates"),
    ("Our walking club reached the summit in the rain. One member took a group photograph.",
     "Hugo took the photograph.", "The rain soon stopped.",
     "Who took the photograph on the summit?", "Hugo"),
    ("Our tickets included a guided visit to a cheese factory. We sampled some cheese afterwards.",
     "The visit lasted ninety minutes.", "The cheese was delicious.",
     "How many minutes did the visit last?", "ninety"),
    ("A courier delivers produce to two restaurants. A different chef signs for each delivery.",
     "Pablo signs for the earlier delivery.", "Pablo signs for the later delivery.",
     "Who signs for the earlier delivery?", "Pablo"),
)


def missing():
    result = []
    for i, (context, fact, distractor, question, answer) in enumerate(_EVIDENCE):
        def prompt(sentence):
            story = context + " " + sentence
            if i % 2:
                return (f"{question}\n\n{story}\n\nCopy one word from the story. "
                        "If the story does not tell you, reply unknown.")
            return (f"{story}\n\n{question}\nGive one word from the text. "
                    "If there is not enough information, answer unknown.")

        result.append(((prompt(fact), answer), (prompt(distractor), "unknown")))
    return result
