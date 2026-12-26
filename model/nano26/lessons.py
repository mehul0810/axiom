"""Original training passages with paired questions and counterfactual evidence.

Each scene has three independently removable facts. Vary what is disclosed,
what is asked, question wording and sentence order independently. The same
question can have a different answer, or no answer, in another passage.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import random
import re

Row = tuple[str, str, str]
Pair = tuple[Row, Row]


@dataclass(frozen=True)
class _Scene:
    context: str
    # Each tuple holds one self-contained fact, its answer key, and two
    # phrasings of the question. No other fact may imply that answer.
    first: tuple[str, str, str, str]
    second: tuple[str, str, str, str]
    third: tuple[str, str, str, str]
    # A related detail can mention a subject without disclosing the answer.
    alternatives: tuple[str, str, str] | None = None
    # Some introductions are essential to understand the facts. Others can
    # be replaced by a closing sentence that puts the same facts in context.
    closing: str = ""


_VALUES = {
    "who": (
        "Robert Field", "Ivy Kent", "Nora Bailey", "Charlie Park", "Isabel Gray",
        "Wendy Miles", "Jun Li", "Mia Brooks", "Reed Taylor", "George Hall",
        "Louisa Burke", "Max Rios", "Kate Morris", "Ishaan Patel", "Chloe Miles",
        "Ana", "Eli", "Dana", "Kay", "Ray", "Mary", "John", "Lisa", "Ali", "Leo",
        "Tim", "Tom", "Tess", "Hanna", "Joan", "Clare", "Mina", "Paul", "Finn",
        "Jia", "Amir", "Theo", "Henry", "Luz", "Ed", "Ada", "Max", "Charlotte",
        "Alia", "Petra", "Reza", "Mai", "Fatima", "Lin", "Rosa", "Ravi", "Arun",
        "Rani", "Ben", "Ira", "Tariq", "Hugo", "Joy", "Uma", "Mei", "Ken", "Lou",
        "Ada Wells", "Maya Li", "Tim Fox", "June Kim", "Alex Young", "Jo Ray",
        "Mei Wong", "Hugo James", "Anya Bell", "Bo Cruz", "Tina Cole", "Ben Diaz",
        "Theo Hart", "Kim Dunn", "Pat King", "Sam Reed", "Ana Roy", "Jim Snow",
        "Kai Stone", "Dee West", "Jo Green", "Maria Diaz", "Ian Cross", "Luis Vega",
        "Lee Park", "Amir Malik", "Elena Reed", "Sue White", "Helen Ford", "John Roe",
        "Nia Jones", "Inez Lee", "Ben Brown", "Rob Mills", "Sara Gray", "Pat Evans",
    ),
    "where": (
        "White Pine Creek", "Cherry Tree Lake", "North College Hill", "Red Stone Island",
        "North Bay", "Old Port", "Green Hill", "Hill Farm", "Rockford", "High Point",
        "Pine Lake", "Five Oaks", "New Cross", "Bay City", "East Market", "Old Mill",
        "Garden City", "Oak Hill", "White River", "West Park", "Oak Lodge", "North End",
        "Red House", "Port Smith", "Pine Grove", "Sand Point", "River Bend", "West Gate",
        "Old Bridge", "East Point", "Gray Rock", "Silver Bay", "Cedar Hill", "Stone Cross",
        "South Lake Road", "Mount Hope Park", "Port Silver Bay", "Little Green Hill",
        "Cedar Wood Park", "Stone Creek Mill", "Old River Road", "King Street West",
        "North Hill Station", "Red Rock Island", "Black Water Bay", "River Road East",
        "Red Rock", "Lake View", "Red Lion", "Red Barn", "South Bank", "Sea View",
    ),
    "site": (
        "old stone bridge", "west picnic area", "wooden foot bridge", "main train station",
        "small wooden bridge", "main market square", "back garden gate", "blue ticket booth",
        "tea shop", "car park", "bus stop", "post office", "garden wall",
        "wooden bench", "stone arch", "church steps", "north gate", "old fort",
        "old well", "white tent", "river bank", "picnic table", "south entrance",
        "low wall", "train station", "farm gate", "front desk", "ticket booth",
        "boat ramp", "fish market", "town square", "bike rack", "tall tree",
        "boat dock", "hotel", "fountain", "bridge", "museum", "tower",
    ),
    "room": (
        "main dining room", "south reading room", "upstairs study", "new art gallery",
        "old school hall", "large meeting room", "back stair hall", "west conference room",
        "front hall", "blue room", "west wing", "kitchen", "east gallery",
        "main office", "south hall", "north tower", "work room", "old gym",
        "basement", "back room", "upper hall", "music room", "loft", "lobby",
        "side hall", "sun room", "dance studio", "small theater", "art room",
    ),
    "day": ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"),
    "time": (
        "6:17 am", "7:44 am", "8:28 am", "10:10 am", "10:54 am", "11:02 am",
        "1:35 pm", "2:52 pm", "3:45 pm", "4:04 pm", "5:50 pm", "8:30 pm",
        "6:05 am", "7 am", "7:22 am", "8:40 am", "8:08 am", "9 am", "10:55 am",
        "11 am", "11:31 am", "noon", "12:07 pm", "1 pm", "2:30 pm", "3:05 pm",
        "4:15 pm", "4 pm", "5:40 pm", "6 pm", "6:25 pm", "7:10 pm", "8 pm", "9 pm",
    ),
    "date": (
        "January 2", "January 28", "February 18", "March 31", "April 3", "April 27",
        "May 1", "June 8", "June 14", "July 26", "August 9", "September 30",
        "October 16", "November 5", "November 22", "December 4", "December 31",
    ),
    "eggs": tuple(str(i) for i in range(2, 16)),
    "number": tuple(str(i) for i in range(2, 52)) + ("57", "66", "70", "81", "93", "100"),
    "amount": (
        "two", "three", "four", "five", "six", "seven", "nine", "ten", "twelve",
        "thirteen", "fifteen", "sixteen", "eighteen", "twenty", "thirty", "forty",
        "fifty", "sixty", "ninety", "one hundred",
    ),
    "color": (
        "red", "blue", "green", "yellow", "black", "white", "gold", "gray", "pink",
        "teal", "maroon", "brown", "violet", "silver", "navy", "coral", "purple",
        "dark blue", "light green", "sky blue", "pale pink", "deep red", "sea green",
    ),
    "item": (
        "blue glass bottle", "red leather bag", "gold pocket watch", "small wooden box",
        "old train ticket", "silver hair clip", "small toy bear", "black felt hat",
        "watch", "brass key", "silver ring", "blue hat", "pocket map", "black pen",
        "phone", "camera", "small book", "red scarf", "coin purse", "toy car",
        "train pass", "gold chain", "glass bead", "old coin", "ticket", "white glove",
        "paper fan", "wooden fish", "postcard", "paint brush", "hand mirror", "bell",
    ),
    "food": (
        "fresh orange juice", "sweet corn soup", "black coffee beans", "green apple juice",
        "fresh white bread", "peanut butter", "brown rice cakes", "ground black pepper",
        "rice", "black beans", "bread", "red apples", "green tea", "sea salt",
        "dark chocolate", "oats", "brown sugar", "honey", "hot sauce", "rice flour",
        "corn", "olive oil", "peas", "orange juice", "pears", "lime juice", "tea cakes",
        "rye bread", "coffee", "dry fruit", "milk", "white cheese", "apple pie",
    ),
    "title": (
        "A House by Water", "Three Men in Town", "The Red Kite", "A Day at Sea",
        "Cold Water", "The Long Run", "Summer Rain", "My Brother", "A New Day",
        "Out to Sea", "The Last Mile", "Far from Home", "Nine Lives", "Over the Moon",
        "High Tide", "Here Again", "Before Dawn", "Winter Sun", "Bird Song",
        "The Third Door", "Safe and Sound", "A Small World", "No Way Back", "After Dark",
        "A Long Way Home", "Back in the Day", "The End of Time", "Life on the Road",
        "A Room for Two", "The Old Oak Tree", "One Day in June", "The Boy at Sea",
        "A Place to Stay", "The Road to Nowhere", "In the Garden", "Before the Storm",
        "Cloud Nine", "Good Morning", "Two Friends", "Paper Boats", "Still Life",
    ),
    "animal": (
        "red fox", "field mouse", "brown bear", "deer", "wild horse", "rabbit",
        "gray wolf", "black cat", "blue bird", "wood duck", "goose", "white dog",
        "crow", "mountain goat", "barn owl", "red squirrel", "wild pig", "badger",
    ),
    "material": (
        "dark green glass", "red pine wood", "black walnut", "white marble",
        "polished metal", "stained glass", "red brick", "light gray stone",
        "wood", "steel", "glass", "brass", "stone", "iron", "clay", "resin",
        "plastic", "copper", "white gold", "silver", "tin", "bronze", "marble",
        "red oak", "pine", "teak", "black stone", "clear glass", "blue clay",
    ),
}


_TRANSIT = (
    _Scene(
        "The express has three stops today.",
        ("Board at {where} for the start of the trip.", "where",
         "Where does the trip begin?", "Which stop is the departure point?"),
        ("We turn around at {where2}, the last stop.", "where2",
         "What is the final stop?", "Where does the express turn back?"),
        ("The only stop on the way is {where3}.", "where3",
         "Which stop is in the middle?", "Where does the express stop between the two ends?"),
        closing="Please check the express schedule again before you travel.",
    ),
    _Scene(
        "Ferry times for {day}. All three crossings use the same dock.",
        ("The {time} sailing has been called off.", "time",
         "Which departure was canceled?", "What time was the crossing that will not run?"),
        ("The boat at {time2} is for foot passengers only.", "time2",
         "Which departure takes only people on foot?", "What time is the walk-on service?"),
        ("Bring your car on the {time3} crossing.", "time3",
         "Which sailing accepts cars?", "What time does the car ferry leave?"),
        ("A sailing was canceled due to high winds.",
         "Foot passengers should use the side gate.",
         "Cars need a separate ticket."),
        closing="These changes to the ferry service on {day} apply to one dock only.",
    ),
    _Scene(
        "We took separate buses home after the game.",
        ("{who} got off by the {site}.", "site",
         "Where did {who} get off?", "At which landmark did {who} leave the bus?"),
        ("For {who2}, the ride ended at the {site2}.", "site2",
         "Where did the ride end for {who2}?", "Where did {who2} get off?"),
        ("It was the {site3} where {who3} stepped off.", "site3",
         "Where did {who3} leave the bus?", "Where did {who3} step off?"),
        ("{who} bought a ticket on the bus.",
         "{who2} took the bus with a friend.",
         "{who3} sat near the driver."),
        closing="We all took different buses after the game and got home before dark.",
    ),
    _Scene(
        "A message for travelers going to {where}.",
        ("The old printed guide still shows platform {number} for our train.", "number",
         "Which platform number is in the guide?", "What number did the old guide give?"),
        ("Use platform {number2} for our train today.", "number2",
         "Which platform number should we use?", "What is the current departure platform number?"),
        ("Our seats are in car {number3}, by the window.", "number3",
         "What is our car number?", "What is the number of our train car?"),
        closing="Please pass this information on to anyone else traveling to {where}.",
    ),
)

_STORIES = (
    _Scene(
        "I came home with three things from the fair.",
        ("At the first stall I bought the {item}.", "item",
         "What did I buy?", "Which item did I buy at the first stall?"),
        ("The {item2} was a gift from {who}.", "item2",
         "What did {who} give me?", "Which item was a present?"),
        ("My prize for hitting the target was the {item3}.", "item3",
         "Which item did I win?", "What was the prize for hitting the target?"),
        ("I bought something at the first stall.",
         "{who} gave me a present in a paper bag.",
         "I won a prize for hitting the target."),
        closing="I brought all three things home from the fair.",
    ),
    _Scene(
        "In the family album there is a picture of a boat.",
        ("Behind the camera was {who}.", "who",
         "Who took the picture?", "Who was the photographer?"),
        ("The child waving from the deck is {who2}.", "who2",
         "Who was waving?", "Which child can you see on deck?"),
        ("On the back, {who3} wrote the date in pencil.", "who3",
         "Who added the date?", "Whose writing is on the back?"),
    ),
    _Scene(
        "We used three different sets for our play about a ship.",
        ("The story opens in {where}.", "where",
         "Where does the story begin?", "Where is the first scene set?"),
        ("For the very last scene we are in {where2}.", "where2",
         "Where does the play end?", "Where is the final scene set?"),
        ("Halfway through the play the action shifts to {where3}.", "where3",
         "Where does the action move halfway through the play?", "Which place is shown in the middle?"),
        closing="We had to build three sets for our play about the ship.",
    ),
    _Scene(
        "On a walk with {who}, I found three tracks in the snow.",
        ("A {animal} had crossed the path by the creek.", "animal",
         "Which animal left tracks near the water?", "What crossed the path by the creek?"),
        ("Under the oak I saw prints left by a {animal2}.", "animal2",
         "Whose tracks were under the tree?", "What made the prints by the oak?"),
        ("The trail at the cave belonged to a {animal3}.", "animal3",
         "What animal left a trail at the cave?", "Whose tracks were at the cave?"),
        closing="I saw all these tracks in the snow on a walk with {who}.",
    ),
)

_MAIL = (
    _Scene(
        "Team, please use the new list for the {where} account.",
        ("For a question about payment, write to {who}.", "who",
         "Who handles payment questions?", "Who can help with a bill?"),
        ("{who2} deals with returns, including damaged goods.", "who2",
         "Who can arrange a return?", "Who deals with damaged goods?"),
        ("All new orders go straight to {who3}.", "who3",
         "Who takes new orders?", "Who should receive an order?"),
        closing="Please keep these new contacts for the {where} account in your address book.",
    ),
    _Scene(
        "Re: My leave next week\nI found cover for all three days.",
        ("{day} is the day {who} can take.", "day",
         "Which day can {who} cover?", "What day will {who} fill in?"),
        ("Thanks to {who2} for taking my place on {day2}.", "day2",
         "On what day will {who2} cover for me?", "Which day did {who2} agree to take?"),
        ("On {day3}, {who3} will sit at my desk.", "day3",
         "What day is {who3} at my desk?", "Which day will {who3} cover?"),
        ("{who} asked about my hours.",
         "I left {who2} a list of phone numbers.",
         "{who3} picked up a spare key."),
        closing="I have cover for my three days of leave next week. Thanks, team.",
    ),
    _Scene(
        "Hi {who}, here are the rooms for the staff visit.",
        ("Take our guests to the {room} for coffee.", "room",
         "Where will guests have coffee?", "Where should I take the guests for coffee?"),
        ("The actual interview takes place in the {room2}.", "room2",
         "Where is the interview?", "Which room is for interviewing visitors?"),
        ("Have everyone leave their bags in the {room3}.", "room3",
         "Where do the bags go?", "Which room is for luggage?"),
        closing="Thanks for showing our visitors around the building, {who}.",
    ),
    _Scene(
        "Subject: The next issue\nPlease check the dates before replying.",
        ("Send contest entries by {date} at the latest.", "date",
         "When are contest entries due?", "What is the deadline for the contest?"),
        ("{date2} is our new date for going to press.", "date2",
         "What is the new print date?", "When will the issue go to press now?"),
        ("Ignore the original print date of {date3}.", "date3",
         "Which date should we ignore?", "What was the original print date?"),
        ("Send contest entries by email.",
         "We have set a new date to go to press.",
         "The first print date was a mistake."),
        closing="Please check these dates for the next issue before you reply.",
    ),
)

_FIELD = (
    _Scene(
        "From the field book of {who}. The team watched three nests.",
        ("The team counted {eggs} eggs in the nest by the road.", "eggs",
         "How many eggs were by the road?", "What was the count at the roadside nest?"),
        ("The nest in the reeds held {eggs2} eggs.", "eggs2",
         "How many eggs were in the reeds?", "What was the egg count among the reeds?"),
        ("In the tree, the team found {eggs3} eggs.", "eggs3",
         "How many eggs were up in the tree?", "What was the count in the tree nest?"),
        closing="These are the counts from the three nests in the field book of {who}.",
    ),
    _Scene(
        "Wildlife camera log from {where}.",
        ("At {time}, a {animal} came into view.", "time",
         "When was the {animal} seen?", "What time did the {animal} appear?"),
        ("A {animal2} entered the frame at {time2}.", "time2",
         "At what time was the {animal2} seen?", "When did the {animal2} appear?"),
        ("The image of a {animal3} carries the time {time3}.", "time3",
         "When did the camera capture the {animal3}?", "What time is shown for the {animal3}?"),
        ("A {animal} came up to the camera.",
         "A {animal2} was caught on film by the water.",
         "The picture of a {animal3} was a little dark."),
        closing="Our camera in {where} ran all day and all night.",
    ),
    _Scene(
        "We put three flags on the survey map of {where}.",
        ("A patch of dry ground has a {color} flag.", "color",
         "What color marks dry ground?", "Which flag color shows the dry patch?"),
        ("Look for the {color2} flag if you need drinking water.", "color2",
         "Which color marks drinking water?", "What color flag points to water for drinking?"),
        ("The {color3} flag shows where we set up camp.", "color3",
         "What color is the camp flag?", "Which flag color marks the campsite?"),
        closing="These flags appear on our new survey map of {where}.",
    ),
    _Scene(
        "Our team measured the depth of the river on {day}.",
        ("The water under the bridge was {number} inches deep.", "number",
         "How many inches deep was it under the bridge?", "What was the depth in inches at the bridge?"),
        ("By the dam the reading was {number2} inches.", "number2",
         "How many inches did we measure by the dam?", "What was the depth in inches at the dam?"),
        ("At the bend we recorded a depth of {number3} inches.", "number3",
         "How many inches deep was the river at the bend?", "What was the reading in inches at the bend?"),
    ),
)

_MARKET = (
    _Scene(
        "Shopping notes for {who}.",
        ("I crossed the {food} off the list because we have plenty.", "food",
         "What do we already have enough of?", "What did I remove from the list?"),
        ("Pick up the {food2} from the store on your way back.", "food2",
         "What should come from the store?", "What should you pick up on the return trip?"),
        ("I paid for the {food3} online last night.", "food3",
         "What did I pay for online?", "What did I buy last night?"),
        closing="Thanks for doing the shopping this week, {who}. The bags are in the car.",
    ),
    _Scene(
        "At the market in {where}, the stalls have numbers.",
        ("Stall {number} sells fresh fish.", "number",
         "What number is the fish stall?", "At which stall number can I buy fish?"),
        ("Stop at stall {number2} for fresh flowers.", "number2",
         "What is the flower stall number?", "Which stall number should I visit for flowers?"),
        ("For used books, try number {number3} near the entrance.", "number3",
         "What is the stall number for secondhand books?", "Which stall number sells used books?"),
        closing="The market in {where} is open all year, even in bad weather.",
    ),
    _Scene(
        "Our shop in {where} has different hours through the week.",
        ("On {day}, we open at {time}.", "time",
         "At what time do you open on {day}?", "When does the shop open on {day}?"),
        ("Doors open at {time2} on {day2}.", "time2",
         "What is the opening time for {day2}?", "When can I first come in on {day2}?"),
        ("Our {day3} opening time is {time3}.", "time3",
         "When does the shop open on {day3}?", "What time do the doors open on {day3}?"),
        ("Parking is free on {day}.",
         "On {day2} you can bring your dog.",
         "Come on {day3} for our sale."),
        closing="These hours apply only to the shop in {where}. We close late this week.",
    ),
    _Scene(
        "Please check the labels on the boxes before you leave.",
        ("The {color} box holds the {food}.", "food",
         "What is in the {color} box?", "What did we put in the {color} box?"),
        ("Look in the {color2} box for the {food2}.", "food2",
         "What does the {color2} box contain?", "Which food goes in the {color2} box?"),
        ("We packed the {food3} in the {color3} box.", "food3",
         "What is inside the {color3} box?", "Which food did we pack in the {color3} box?"),
        ("The {color} box is light enough to carry.",
         "I left the {color2} box by the door.",
         "The handle on the {color3} box is broken."),
        closing="Please check the labels on the boxes once more before you leave.",
    ),
)

_ART = (
    _Scene(
        "Three paintings hang in the entrance hall at {where}.",
        ("The one on the left is called {title}.", "title",
         "What is the title on the left?", "Which work hangs on the left?"),
        ("In the middle is {title2}, a small oil painting.", "title2",
         "Which painting is in the center?", "What is the name of the middle painting?"),
        ("Look to the right for {title3}.", "title3",
         "Which work is on the right?", "What title is on the right?"),
        ("The frame on the left has a small crack.",
         "The middle frame is new.",
         "The work on the right is on loan."),
    ),
    _Scene(
        "Look closely at the statue in the square at {where}.",
        ("The head is made of {material}.", "material",
         "What material forms the head?", "What is the head made from?"),
        ("For the body, the artist chose {material2}.", "material2",
         "What is the body made of?", "Which material did the artist use for the body?"),
        ("The base on which it stands is {material3}.", "material3",
         "What material supports the statue?", "What is the base made of?"),
    ),
    _Scene(
        "The museum owns three versions of {title}.",
        ("The original is on display in the {room}.", "room",
         "Where can I see the original?", "Which room holds the original work?"),
        ("Find the copy in the {room2} near the window.", "room2",
         "Where is the copy?", "Which room has the reproduction?"),
        ("A rough study hangs in the {room3}.", "room3",
         "Which room has the rough study?", "Where is the early study on display?"),
        closing="You can see the different versions of {title} with a single museum ticket.",
    ),
    _Scene(
        "The club gave three prizes for photographs this year.",
        ("{who} won with a picture of the coast.", "who",
         "Who photographed the coast?", "Whose winning picture shows the coast?"),
        ("A portrait earned a prize for {who2}.", "who2",
         "Who won for a portrait?", "Who took the winning portrait?"),
        ("The prize for street photography went to {who3}.", "who3",
         "Who received the street photography award?", "Who won for a street picture?"),
        closing="The club will show the winning photos in the town hall this weekend.",
    ),
)

_SHOW = (
    _Scene(
        "Extract from the credits of {title}.",
        ("The script was written by {who}.", "who",
         "Who wrote the script?", "Who was the writer?"),
        ("The director was {who2}.", "who2",
         "Who directed the film?", "Who was the director?"),
        ("{who3} composed the music for the film.", "who3",
         "Who wrote the music?", "Who was the composer?"),
        ("The script took a year to write.",
         "The director also acted in the film.",
         "The music was recorded live."),
        closing="These names appear at the end of the film {title}, just before the lights come up.",
    ),
    _Scene(
        "The program for {day} has changed.",
        ("{title} has taken the opening slot.", "title",
         "What will open the show?", "Which title comes first now?"),
        ("We dropped {title2} from the program.", "title2",
         "Which title was removed?", "What will no longer be performed?"),
        ("The show still ends with {title3}.", "title3",
         "Which title closes the show?", "What will be performed last?"),
        closing="Please share this new program with anyone coming to the show on {day}.",
    ),
    _Scene(
        "Notes from the dress rehearsal on {day}.",
        ("The actor playing the king wore a {color} coat.", "color",
         "What color was the king's coat?", "Which coat color did the king wear?"),
        ("The judge came on in a {color2} coat.", "color2",
         "What was the color of the judge's coat?", "Which color did the judge wear?"),
        ("We gave the cook a {color3} coat.", "color3",
         "What color was the coat for the cook?", "Which coat color went to the cook?"),
        closing="We tried the costumes for the first time at the dress rehearsal on {day}.",
    ),
    _Scene(
        "Radio listings for {day}.",
        ("The jazz show starts at {time}.", "time",
         "What time does the jazz show start?", "What time should I tune in for jazz?"),
        ("Local news begins at {time2} sharp.", "time2",
         "At what time does local news start?", "What time is the local news?"),
        ("A reading of {title} starts at {time3}.", "time3",
         "What time will the reading start?", "At what time can I hear {title}?"),
        ("A live band will play jazz.",
         "Our local news includes a weather report.",
         "There will be a reading of {title}."),
        closing="These radio programs will air on {day}. You can also listen online.",
    ),
)

_SPORT = (
    _Scene(
        "The three medals in the race at {where} went to our team.",
        ("First across the line was {who}.", "who",
         "Who won the race?", "Who finished first?"),
        ("{who2} finished in second place.", "who2",
         "Who came second?", "Who was the runner-up?"),
        ("Third place went to {who3} in a close finish.", "who3",
         "Who took third place?", "Who was third across the line?"),
        closing="Our team won all three medals in the race at {where}.",
    ),
    _Scene(
        "Our club has three home games next week.",
        ("On {day} we play the Stars.", "day",
         "What day do we play the Stars?", "Which day is the game against the Stars?"),
        ("The match against the Kings is on {day2}.", "day2",
         "What day do we meet the Kings?", "Which day is the Kings match?"),
        ("We face the Tigers on {day3} at home.", "day3",
         "Which day will we face the Tigers?", "On what day is the match with the Tigers?"),
        ("Tickets for the Stars game are sold out.",
         "The Kings will wear white.",
         "Tickets for the Tigers game cost less."),
        closing="Our club will play all three games at home next week.",
    ),
    _Scene(
        "Score card from the game in {where}.",
        ("{who} scored {number} points.", "number",
         "How many points did {who} score?", "What was the score for {who}?"),
        ("The total for {who2} was {number2} points.", "number2",
         "How many points did {who2} get?", "What was the point total for {who2}?"),
        ("With a late burst, {who3} made it to {number3} points.", "number3",
         "What was the final score for {who3}?", "How many points did {who3} earn?"),
        ("{who} played in the second half.",
         "We put {who2} on the team at the last minute.",
         "The crowd cheered for {who3}."),
        closing="The scores from the game in {where} went up on the board outside.",
    ),
    _Scene(
        "Marathon instructions for {day}.",
        ("The starting line is beside the {site}.", "site",
         "What is next to the start?", "Which landmark marks the start?"),
        ("Volunteers at the {site2} will hand out water.", "site2",
         "Where can runners get water?", "Where is the water station?"),
        ("Collect your medal at the {site3} after the race.", "site3",
         "Where do runners pick up medals?", "Where will medals be given out?"),
        ("Children will start after the adults.",
         "The water station needs more volunteers.",
         "The medals are made by hand."),
        closing="These are the final instructions for everyone running the marathon on {day}.",
    ),
)

_WORKSHOP = (
    _Scene(
        "Notes for the new crew in the workshop at {where}.",
        ("If a tool breaks, tell {who} right away.", "who",
         "Who should hear about a broken tool?", "Who do I tell if a tool breaks?"),
        ("For help with a drawing, go to {who2}.", "who2",
         "Who can help with drawings?", "Who do I ask about a drawing?"),
        ("Only {who3} can approve extra hours.", "who3",
         "Who can approve overtime?", "Whose approval is needed for extra hours?"),
        closing="All new staff at the workshop in {where} should keep these notes handy.",
    ),
    _Scene(
        "We need to make three parts for the new display model.",
        ("Build the roof out of {material}.", "material",
         "Which material goes on top?", "What should we use for the roof?"),
        ("Use {material2} to make the front door.", "material2",
         "What is the front door made from?", "Which material is for the door?"),
        ("For the floor, use {material3} in place of rubber.", "material3",
         "What replaces rubber?", "Which material is for the floor?"),
        closing="All three parts are for the new display model in the window.",
    ),
    _Scene(
        "Read this before painting the model boat for {who}.",
        ("The deck is {color} and should stay that way.", "color",
         "What color is the deck?", "Which color should stay on the deck?"),
        ("The sides should be {color2} instead of plain wood.", "color2",
         "What color should the sides be?", "Which color goes on the sides?"),
        ("Paint the name {color3} in large letters.", "color3",
         "What color are the letters to be?", "Which color should we use for the name?"),
        ("The deck is ready for the next coat.",
         "We need to sand the sides first.",
         "The name should be easy to read."),
        closing="Please let the paint dry on the model boat before giving it to {who}.",
    ),
    _Scene(
        "A note from {who} about the order for chairs.",
        ("The order calls for {amount} chairs with arms.", "amount",
         "How many chairs need arms?", "How many chairs with arms are on order?"),
        ("We need {amount2} folding chairs for the garden.", "amount2",
         "How many chairs go outside?", "How many folding chairs do we need?"),
        ("Please add {amount3} stools for the bar.", "amount3",
         "How many stools should we add?", "How many seats are for the bar?"),
        closing="Please send a copy of the order to {who} as soon as you can.",
    ),
)

_NEWS = (
    _Scene(
        "The city council met on {date} to discuss three sites.",
        ("The housing plan for {where} was voted down.", "where",
         "Where was the housing plan rejected?", "Which site lost the housing vote?"),
        ("The council approved a new school in {where2}.", "where2",
         "Where will the new school be?", "Which place won approval for a school?"),
        ("A decision on the road at {where3} was delayed.", "where3",
         "Where was the road decision put off?", "Which place is still waiting on a road decision?"),
        ("The housing plan came up for a vote.",
         "The school plan has wide support.",
         "The road project will take a year."),
        closing="The city council discussed all three plans at its meeting on {date}.",
    ),
    _Scene(
        "The local paper printed a correction to the story about {where}.",
        ("It first gave the size of the crowd as {number} people.", "number",
         "What crowd size was first reported?", "How many people did the paper originally report?"),
        ("The correct attendance figure is {number2}.", "number2",
         "How many people actually attended?", "What is the corrected figure?"),
        ("A separate event nearby drew {number3} people.", "number3",
         "How many went to the other event?", "What was the attendance at the nearby event?"),
    ),
    _Scene(
        "Three shops announced plans for next year in {where}.",
        ("The bakery is due to open on {date}.", "date",
         "On what date will the bakery open?", "What is the opening date for the bakery?"),
        ("On {date2}, the flower shop will close for good.", "date2",
         "What is the closing date for the flower shop?", "On which date will the flower shop close?"),
        ("The bike shop will move to larger rooms on {date3}.", "date3",
         "On which date does the bike shop move?", "What date is set for the bike shop move?"),
        ("The bakery will sell fresh bread.",
         "The owner of the flower shop is retiring.",
         "The bike shop needs more space."),
        closing="All three shops are in {where} and plan to make the changes next year.",
    ),
    _Scene(
        "Three new officers joined the board of the local paper.",
        ("{who} was elected to lead the board.", "who",
         "Who is the new board leader?", "Who was elected to lead?"),
        ("Keeping the accounts will be the job of {who2}.", "who2",
         "Who will keep the accounts?", "Who is responsible for the books?"),
        ("The new secretary is {who3}, a former teacher.", "who3",
         "Who became secretary?", "Who took the post of secretary?"),
        closing="The local paper welcomed the new officers at a meeting of the board.",
    ),
)

_CLUB = (
    _Scene(
        "We meet at {where} twice a month to talk about books.",
        ("At the previous meeting we discussed {title}.", "title",
         "Which book did we discuss last time?", "What was the previous book?"),
        ("Bring a copy of {title2} next time.", "title2",
         "What should members bring next time?", "Which book is for the next meeting?"),
        ("We voted against reading {title3}.", "title3",
         "Which book lost the vote?", "Which title was rejected?"),
        closing="Our book group meets twice a month at {where}. New members are welcome.",
    ),
    _Scene(
        "Instructions for our walking group on {day}.",
        ("In heavy rain we'll gather at the {site}.", "site",
         "Where do we gather in heavy rain?", "Where should we meet if it pours?"),
        ("If the sky is clear, meet by the {site2}.", "site2",
         "Where do we meet in clear weather?", "Where do we gather if the sky is clear?"),
        ("At the end of the walk we'll all stop by the {site3}.", "site3",
         "Where does the walk end?", "Which landmark marks the finish?"),
        closing="These plans are for our group walk on {day}. Please bring a coat.",
    ),
    _Scene(
        "A note about the club trip to {where}.",
        ("We moved the departure to {day}.", "day",
         "What day do we leave now?", "Which day is the new departure?"),
        ("The old plan had us leaving on {day2}.", "day2",
         "When did we originally plan to leave?", "Which departure day was dropped?"),
        ("Sign up by {day3} of the week before the trip.", "day3",
         "What day is the deadline for signing up?", "Which day of the previous week is the deadline?"),
        closing="Please check the new arrangements for the club trip to {where} before you sign up.",
    ),
    _Scene(
        "Our club collects supplies for the winter.",
        ("Please bring blankets to the {room}.", "room",
         "Where do the blankets go?", "Which room takes blankets?"),
        ("Drop off boots in the {room2}, by the window.", "room2",
         "Which room is for boots?", "In what room should I leave boots?"),
        ("The {room3} is set aside for coats.", "room3",
         "Where should we put coats?", "Which room is reserved for coats?"),
        ("We need extra blankets this year.",
         "Bring boots in pairs.",
         "Please check the pockets of all coats."),
        closing="Our club collects these supplies every winter for families in the area.",
    ),
)

_LETTERS = (
    _Scene(
        "Dear {who}, I wanted to tell you about my trip.",
        ("I visited my aunt in {where}.", "where",
         "Where did I visit my aunt?", "Which place did I visit to see my aunt?"),
        ("It was in {where2} that I lost my bag.", "where2",
         "Where did I lose my bag?", "Where did my bag go missing?"),
        ("My best pictures came from {where3}.", "where3",
         "Where were my best pictures taken?", "Which place gave me my best photos?"),
        ("My aunt was glad to see me.",
         "I eventually found my lost bag.",
         "The best pictures came out in black and white."),
        closing="Thanks for asking about my trip, {who}. I will send you some pictures.",
    ),
    _Scene(
        "Here is how my friends helped with the move to {where}.",
        ("{who} lent me a truck for the day.", "who",
         "Whose truck did I borrow?", "Who lent me a truck?"),
        ("I had help from {who2} with the heavy boxes.", "who2",
         "Who helped with the heavy boxes?", "Who gave me a hand with the boxes?"),
        ("The person who drove the truck was {who3}.", "who3",
         "Who drove the truck?", "Who was the driver?"),
        closing="My friends made the move to {where} much easier than I expected.",
    ),
    _Scene(
        "Dear {who}, I found three things while cleaning the house.",
        ("Lying under my bed was the {item}.", "item",
         "What was under my bed?", "Which item did I find beneath the bed?"),
        ("The {item2} turned up inside a cupboard.", "item2",
         "What was in the cupboard?", "What did I find inside a cupboard?"),
        ("I found the {item3} behind the clock.", "item3",
         "What was behind the clock?", "Which item turned up behind the clock?"),
        closing="I found all these things while cleaning the house, {who}.",
    ),
    _Scene(
        "Thanks for inviting me to stay in {where} next week.",
        ("My flight gets in at {time} on Monday.", "time",
         "What time will my flight arrive?", "What is my Monday arrival time?"),
        ("Let's meet on Tuesday at {time2}.", "time2",
         "What time did I suggest for our meeting?", "When shall we meet on Tuesday?"),
        ("My return flight leaves on Friday at {time3}.", "time3",
         "What time will I fly back?", "What is my Friday departure time?"),
        ("The flight on Monday is nearly full.",
         "I hope we can meet on Tuesday.",
         "My flight home is on Friday."),
        closing="Thanks again for inviting me to stay in {where} next week.",
    ),
)

_GENRES = {
    "transit": _TRANSIT, "short_story": _STORIES, "office_mail": _MAIL,
    "field_notes": _FIELD, "shopping": _MARKET, "exhibition": _ART,
    "entertainment": _SHOW, "sports": _SPORT, "workshop": _WORKSHOP,
    "local_news": _NEWS, "club": _CLUB, "letters": _LETTERS,
}
_INSTRUCTIONS = (
    "Copy just the answer from the passage. Write unknown if the answer is missing.",
    "Use the exact words in the text or say unknown if it does not say.",
    "Give only the answer as written, or unknown if the passage gives no answer.",
    "Answer using the text below. If you cannot tell, reply unknown.",
    "Find the answer in the passage. If it is not there, write unknown.",
    "Reply with a word or phrase from the text. Use unknown for missing information.",
)
_SLOTS = re.compile(r"{([a-z]+[23]?)}")


def _pair(family, instruction, sentences, questions, fields, absent):
    body = " ".join(sentences).format_map(fields)
    rows = []
    for key, wording in questions:
        question = wording.format_map(fields)
        prompt = f"{instruction}\n\n{body}\n\n{question}"
        value = fields[key]
        if key == absent:
            if value.casefold() in body.casefold():
                return None
            answer = "unknown"
        else:
            if (prompt.casefold().count(value.casefold()) != 1
                    or not re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", body)):
                return None
            answer = value
        rows.append((family, prompt, answer))
    return rows[0], rows[1]


def _variants(rng, family, scene, hidden, skip, left, right, seen):
    facts = [scene.first, scene.second, scene.third]
    asked = [fact for i, fact in enumerate(facts) if i != skip]
    questions = [(fact[1], fact[2 + variant]) for fact, variant in zip(asked, (left, right))]
    rng.shuffle(questions)
    absent = facts[hidden][1] if hidden is not None else None
    sentences = [fact[0] for i, fact in enumerate(facts) if i != hidden]
    if hidden is not None and scene.alternatives:
        sentences.append(scene.alternatives[hidden])
    rng.shuffle(sentences)
    if scene.closing and rng.randrange(2):
        sentences.append(scene.closing)
    else:
        sentences.insert(0, scene.context)
    instruction = rng.choice(_INSTRUCTIONS)
    keys = [fact[1] for fact in facts]
    selectors = sorted(set(_SLOTS.findall(" ".join(sentences))) - set(keys))

    for _ in range(128):
        # Change the evidence for the same questions. Reuse the same candidate
        # values in different roles to discourage answering by vocabulary.
        fields = {key: rng.choice(_VALUES[key.rstrip("23")]) for key in selectors}
        if any(a.casefold() in b.casefold() for i, a in fields.items()
               for j, b in fields.items() if i != j):
            continue
        values = rng.sample(_VALUES[keys[0]], 3)
        fields.update(zip(keys, values))
        other = dict(fields)
        other.update(zip(keys, values[1:] + values[:1]))
        original = _pair(family, instruction, sentences, questions, fields, absent)
        changed = _pair(family, instruction, sentences, questions, other, absent)
        if original and changed:
            bodies = {pair[0][1].split("\n\n")[1] for pair in (original, changed)}
            if len(bodies) == 2 and bodies.isdisjoint(seen):
                seen.update(bodies)
                return original, changed
    raise ValueError(f"Could not produce unique examples for {family}: {scene.context}")


def training() -> list[Row]:
    """Return adjacent question pairs, followed by their counterfactual pairs."""
    rng = random.Random(26013)
    seen = set()
    rows = []
    for family, scenes in _GENRES.items():
        for scene in scenes:
            # Half the texts omit a fact. In a third of those cases that fact
            # is not queried. A short text alone cannot identify a missing answer.
            for draw in product((None, None, None, 0, 1, 2), range(3), range(2), range(2)):
                for pair in _variants(rng, family, scene, *draw, seen):
                    rows.extend(pair)
    return rows
