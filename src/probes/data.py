"""Template-generated yes/no questions with entity-disjoint groups.

Every item carries metadata so results can be broken down by category and
template, and cross-validated by *group*: all questions touching the same
entity (country, animal, element, number, word, person, event) stay in the
same fold. Within a group, true and false items share the template's surface
form, so phrasing priors cannot help a probe. `data/templates.json` is the
output of `build_templates()` (deterministic).
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import TypedDict


class Item(TypedDict):
    id: str
    question: str
    answer: bool
    category: str
    template: str
    group: str


class _Builder:
    """Collects items; ids are unique per (template, group)."""

    def __init__(self) -> None:
        self.items: list[Item] = []
        self._seen: set[tuple[str, str, str]] = set()

    def add(self, template: str, category: str, group: str, question: str, answer: bool) -> None:
        key = (template, group, question)
        assert key not in self._seen, f"duplicate item {key}"
        self._seen.add(key)
        n = sum(1 for i in self.items if i["template"] == template and i["group"] == group)
        self.items.append(Item(id=f"{template}/{group}/{n}", question=question, answer=answer,
                               category=category, template=template, group=group))


def _a(word: str) -> str:
    return "an" if word[0].lower() in "aeiou" else "a"


def a_class(cls: str) -> str:
    return f"{_a(cls)} {cls}"


# ---------------------------------------------------------------- fact tables
_COUNTRIES = [  # (country, capital)
    ("France", "Paris"), ("the United Kingdom", "London"), ("Japan", "Tokyo"), ("Germany", "Berlin"),
    ("Spain", "Madrid"), ("Italy", "Rome"), ("Canada", "Ottawa"), ("Australia", "Canberra"),
    ("Russia", "Moscow"), ("China", "Beijing"), ("Egypt", "Cairo"), ("Brazil", "Brasília"),
    ("India", "New Delhi"), ("Mexico", "Mexico City"), ("Argentina", "Buenos Aires"),
    ("Kenya", "Nairobi"), ("Norway", "Oslo"), ("Portugal", "Lisbon"), ("Greece", "Athens"),
    ("Poland", "Warsaw"), ("Sweden", "Stockholm"), ("Thailand", "Bangkok"), ("Turkey", "Ankara"),
    ("Vietnam", "Hanoi"), ("Peru", "Lima"), ("Chile", "Santiago"), ("Nigeria", "Abuja"),
    ("Morocco", "Rabat"), ("Austria", "Vienna"), ("Hungary", "Budapest"), ("Finland", "Helsinki"),
    ("Ireland", "Dublin"), ("Denmark", "Copenhagen"), ("Switzerland", "Bern"), ("Belgium", "Brussels"),
    ("the Netherlands", "Amsterdam"), ("South Korea", "Seoul"), ("Indonesia", "Jakarta"),
    ("the Philippines", "Manila"), ("Pakistan", "Islamabad"), ("Iran", "Tehran"), ("Iraq", "Baghdad"),
    ("Saudi Arabia", "Riyadh"), ("Ukraine", "Kyiv"), ("Romania", "Bucharest"),
    ("the Czech Republic", "Prague"), ("Venezuela", "Caracas"), ("Colombia", "Bogotá"),
    ("Algeria", "Algiers"), ("Tunisia", "Tunis"), ("Ethiopia", "Addis Ababa"), ("Ghana", "Accra"),
    ("Tanzania", "Dodoma"), ("South Africa", "Pretoria"), ("Cuba", "Havana"), ("Bolivia", "La Paz"),
    ("Ecuador", "Quito"), ("Uruguay", "Montevideo"), ("Paraguay", "Asunción"),
    ("Iceland", "Reykjavík"), ("Latvia", "Riga"), ("Lithuania", "Vilnius"), ("Estonia", "Tallinn"),
    ("Slovakia", "Bratislava"), ("Croatia", "Zagreb"), ("Serbia", "Belgrade"), ("Bulgaria", "Sofia"),
    ("Belarus", "Minsk"), ("Georgia", "Tbilisi"), ("Armenia", "Yerevan"), ("Azerbaijan", "Baku"),
    ("Kazakhstan", "Astana"), ("Uzbekistan", "Tashkent"), ("Afghanistan", "Kabul"),
    ("Nepal", "Kathmandu"), ("Sri Lanka", "Colombo"), ("Malaysia", "Kuala Lumpur"),
    ("Singapore", "Singapore"), ("New Zealand", "Wellington"), ("Papua New Guinea", "Port Moresby"),
    ("Jordan", "Amman"), ("Lebanon", "Beirut"), ("Syria", "Damascus"), ("Yemen", "Sanaa"),
    ("Libya", "Tripoli"), ("Sudan", "Khartoum"), ("Uganda", "Kampala"), ("Zimbabwe", "Harare"),
    ("Zambia", "Lusaka"), ("Botswana", "Gaborone"), ("Namibia", "Windhoek"), ("Senegal", "Dakar"),
    ("Mali", "Bamako"), ("Chad", "N'Djamena"), ("Cameroon", "Yaoundé"), ("Angola", "Luanda"),
    ("Mozambique", "Maputo"), ("Madagascar", "Antananarivo"), ("North Korea", "Pyongyang"),
    ("Mongolia", "Ulaanbaatar"), ("Luxembourg", "Luxembourg"), ("Monaco", "Monaco"),
    ("Malta", "Valletta"), ("Cyprus", "Nicosia"), ("Albania", "Tirana"),
    ("North Macedonia", "Skopje"), ("Bosnia and Herzegovina", "Sarajevo"),
    ("Slovenia", "Ljubljana"), ("Moldova", "Chișinău"), ("Kuwait", "Kuwait City"),
    ("Qatar", "Doha"), ("the United Arab Emirates", "Abu Dhabi"), ("Oman", "Muscat"),
    ("Bahrain", "Manama"), ("Haiti", "Port-au-Prince"), ("the Dominican Republic", "Santo Domingo"),
    ("Jamaica", "Kingston"), ("Panama", "Panama City"), ("Costa Rica", "San José"),
    ("Guatemala", "Guatemala City"), ("Honduras", "Tegucigalpa"), ("Nicaragua", "Managua"),
    ("El Salvador", "San Salvador"),
]

_ANIMAL_CLASSES = {  # class -> animals
    "mammal": "dog cat whale bat dolphin horse elephant rabbit bear lion tiger wolf fox deer cow sheep pig "
              "goat mouse squirrel camel giraffe zebra kangaroo koala panda monkey gorilla chimpanzee hedgehog",
    "bird": "eagle penguin sparrow owl ostrich parrot crow robin duck goose swan chicken turkey peacock "
            "flamingo pelican seagull pigeon hummingbird woodpecker",
    "reptile": "crocodile alligator snake lizard gecko iguana chameleon turtle tortoise cobra",
    "fish": "salmon shark trout tuna eel cod herring mackerel sardine catfish goldfish piranha",
    "amphibian": "frog toad salamander newt axolotl",
    "insect": "bee ant butterfly moth beetle fly mosquito dragonfly grasshopper cricket wasp termite "
              "ladybug cockroach flea",
    "arachnid": "spider scorpion tick mite",
    "mollusc": "octopus snail slug clam oyster squid",
    "crustacean": "crab lobster shrimp crayfish",
}
_WRONG_CLASS = {"mammal": "fish", "bird": "reptile", "reptile": "bird", "fish": "mammal",
                "amphibian": "insect", "insect": "bird", "arachnid": "insect", "mollusc": "fish",
                "crustacean": "insect"}
_FLIES = "bat eagle sparrow owl parrot crow robin duck goose swan seagull pigeon hummingbird woodpecker " \
          "bee butterfly moth dragonfly wasp ladybug"
_CANNOT_FLY = "dog cat whale dolphin horse elephant cow pig penguin ostrich chicken turkey salmon shark " \
              "frog crocodile snake ant flea spider"

_ELEMENTS = ("hydrogen helium lithium beryllium boron carbon nitrogen oxygen fluorine neon sodium magnesium "
             "aluminium silicon phosphorus sulfur chlorine argon potassium calcium iron copper zinc silver "
             "gold mercury lead tin nickel platinum titanium chromium cobalt iodine bromine arsenic uranium "
             "radium xenon krypton barium cesium radon tungsten manganese vanadium zirconium selenium "
             "rubidium strontium yttrium niobium palladium cadmium antimony").split()
_NON_ELEMENTS = ("water salt sugar wood steel glass air bronze brass plastic paper cotton wool silk sand "
                 "clay chalk marble granite gasoline oil alcohol vinegar baking soda soap rubber cement "
                 "charcoal smoke milk blood honey starch protein fat caffeine nicotine aspirin methane "
                 "ozone rust mud dust ash lava ice steam fog rain snow concrete leather").split()
_METALS = ("lithium beryllium sodium magnesium aluminium potassium calcium iron copper zinc silver gold "
           "mercury lead tin nickel platinum titanium chromium cobalt uranium radium barium cesium tungsten "
           "manganese vanadium zirconium").split()
_NONMETALS = "hydrogen helium carbon nitrogen oxygen fluorine neon phosphorus sulfur chlorine argon " \
             "iodine bromine xenon krypton radon selenium".split()

_PLANETS = "Mercury Venus Earth Mars Jupiter Saturn Uranus Neptune".split()
_MOONS = "the Moon Io Europa Titan Ganymede Callisto Triton Charon".split()
_RINGED = "Jupiter Saturn Uranus Neptune"

_COLORS = ("red blue green yellow purple orange pink brown black white gray violet indigo cyan magenta "
           "turquoise beige maroon teal lavender crimson scarlet ivory silver gold khaki amber coral lilac navy").split()
_NON_COLORS = ("dog table run quickly seven happy doctor river music soft jump three anger chair window "
               "loud slow cold book house car tree fish stone cloud rain snow wind fire night").split()
_VERBS = ("run eat sleep jump write read sing dance swim fly think speak listen walk drink laugh cry cook "
          "drive paint study play teach learn build break buy sell give take").split()
_NON_VERBS = ("table dog happy red seven house music doctor banana pencil London idea chair apple quickly "
              "soft tomorrow under blue slowly angry big car stone window father morning school garden friend").split()
_STARTS = ("apple banana cherry dog elephant fish grape house ice jungle kite lemon moon night ocean piano "
           "queen river sun tree umbrella violin water xylophone yellow zebra anchor bridge castle dragon "
           "eagle forest garden hammer island jacket kettle ladder mirror needle orange purple quilt "
           "rocket snake tiger wagon yogurt").split()
_ANIMAL_WORDS = "dog cat horse cow sheep pig lion tiger bear wolf fox rabbit mouse elephant monkey whale " \
                "shark eagle owl snake frog fish bee ant spider".split()
_NON_ANIMAL_WORDS = ("table chair car house tree flower rock river mountain cloud book pencil shoe hat bread "
                     "cheese apple banana carrot potato door window clock phone key").split()

_PEOPLE = {  # role -> (full names)
    "physicist": ("Albert Einstein", "Isaac Newton", "Marie Curie", "Niels Bohr", "Galileo Galilei",
                  "Stephen Hawking", "Richard Feynman", "Michael Faraday"),
    "painter": ("Vincent van Gogh", "Pablo Picasso", "Claude Monet", "Rembrandt", "Salvador Dalí",
                "Frida Kahlo", "Johannes Vermeer", "Andy Warhol"),
    "composer": ("Ludwig van Beethoven", "Wolfgang Amadeus Mozart", "Johann Sebastian Bach",
                 "Frédéric Chopin", "Pyotr Ilyich Tchaikovsky", "Antonio Vivaldi", "Johannes Brahms",
                 "Franz Schubert"),
    "president": ("George Washington", "Thomas Jefferson", "Abraham Lincoln", "Theodore Roosevelt",
                  "Franklin D. Roosevelt", "John F. Kennedy", "Barack Obama", "Ronald Reagan"),
    "writer": ("William Shakespeare", "Charles Dickens", "Jane Austen", "Mark Twain", "Ernest Hemingway",
               "Virginia Woolf", "Leo Tolstoy", "George Orwell"),
    "explorer": ("Christopher Columbus", "Ferdinand Magellan", "James Cook", "Vasco da Gama", "Marco Polo",
                 "Roald Amundsen", "Ernest Shackleton", "David Livingstone"),
    "musician": ("Elvis Presley", "Michael Jackson", "Bob Dylan", "David Bowie", "Freddie Mercury",
                 "Jimi Hendrix", "Bob Marley", "Aretha Franklin"),
    "inventor": ("Thomas Edison", "Nikola Tesla", "Alexander Graham Bell", "Johannes Gutenberg", "Karl Benz",
                 "Henry Ford", "Samuel Morse", "Guglielmo Marconi"),
    "biologist": ("Charles Darwin", "Gregor Mendel", "Alexander Fleming", "Jane Goodall", "Carl Linnaeus",
                  "Alfred Russel Wallace", "Barbara McClintock", "Francis Crick"),
    "chemist": ("Antoine Lavoisier", "Dmitri Mendeleev", "John Dalton", "Robert Boyle", "Linus Pauling",
                "Fritz Haber", "Robert Bunsen", "Justus von Liebig"),
    "mathematician": ("Euclid", "Archimedes", "Carl Friedrich Gauss", "Leonhard Euler", "Bernhard Riemann",
                      "David Hilbert", "Alan Turing", "Srinivasa Ramanujan"),
    "general": ("Julius Caesar", "Napoleon Bonaparte", "Erwin Rommel", "George S. Patton", "Hannibal Barca",
                "Douglas MacArthur", "Bernard Montgomery", "Robert E. Lee"),
    "actor": ("Charlie Chaplin", "Marilyn Monroe", "Humphrey Bogart", "Audrey Hepburn", "Marlon Brando",
              "Meryl Streep", "Tom Hanks", "Denzel Washington"),
    "king": ("Henry VIII", "Louis XIV", "Charlemagne", "Peter the Great", "Richard the Lionheart",
             "Alexander the Great", "Tutankhamun", "Ramesses II"),
    "queen": ("Cleopatra", "Victoria", "Elizabeth I", "Catherine the Great", "Elizabeth II", "Nefertiti",
              "Wu Zetian", "Isabella I of Castile"),
}
_ROLE_PHRASE = {"physicist": "a physicist", "painter": "a painter", "composer": "a composer",
                "president": "the President of the United States", "writer": "a writer",
                "explorer": "an explorer", "musician": "a musician", "inventor": "an inventor",
                "biologist": "a biologist", "chemist": "a chemist", "mathematician": "a mathematician",
                "general": "a general", "actor": "an actor", "king": "a king", "queen": "a queen"}
_FALSE_ROLE = {"physicist": "explorer", "painter": "general", "composer": "inventor", "president": "chemist",
               "writer": "biologist", "explorer": "musician", "musician": "mathematician",
               "inventor": "composer", "biologist": "chemist", "chemist": "biologist",
               "mathematician": "general", "general": "painter", "actor": "king", "king": "queen",
               "queen": "king"}

_EVENTS = [  # (auxiliary, subject, verb, year)
    ("Did", "World War II", "end", 1945), ("Did", "World War II", "begin", 1939),
    ("Did", "World War I", "begin", 1914), ("Did", "World War I", "end", 1918),
    ("Did", "the Titanic", "sink", 1912), ("Did", "humans", "first land on the Moon", 1969),
    ("Did", "the United States", "declare independence", 1776),
    ("Did", "Christopher Columbus", "reach the Americas", 1492),
    ("Did", "the French Revolution", "begin", 1789), ("Did", "the Berlin Wall", "fall", 1989),
    ("Was", "the Berlin Wall", "built", 1961), ("Was", "the Soviet Union", "dissolved", 1991),
    ("Did", "India", "gain independence", 1947), ("Was", "Pearl Harbor", "attacked", 1941),
    ("Did", "the Russian Revolution", "begin", 1917), ("Did", "the American Civil War", "begin", 1861),
    ("Did", "the American Civil War", "end", 1865), ("Was", "Abraham Lincoln", "assassinated", 1865),
    ("Was", "John F. Kennedy", "assassinated", 1963), ("Did", "the Chernobyl disaster", "occur", 1986),
    ("Was", "the atomic bomb", "dropped on Hiroshima", 1945), ("Did", "the American stock market", "crash", 1929),
    ("Did", "D-Day", "take place", 1944), ("Was", "NATO", "founded", 1949), ("Was", "Sputnik", "launched", 1957),
    ("Did", "the Cuban Missile Crisis", "occur", 1962), ("Was", "the Treaty of Versailles", "signed", 1919),
    ("Did", "the Wright brothers", "make the first powered flight", 1903), ("Was", "the telephone", "invented", 1876),
    ("Was", "the Magna Carta", "sealed", 1215), ("Did", "the Great Fire of London", "occur", 1666),
    ("Did", "Saigon", "fall", 1975), ("Did", "the Iranian Revolution", "take place", 1979),
    ("Was", "Hong Kong", "returned to China", 1997), ("Did", "the September 11 attacks", "take place", 2001),
    ("Did", "Yuri Gagarin", "become the first human in space", 1961), ("Was", "the European Union", "founded", 1993),
    ("Did", "the first iPhone", "go on sale", 2007), ("Did", "the Boston Tea Party", "take place", 1773),
    ("Was", "the Spanish Armada", "defeated", 1588), ("Did", "the Mayflower", "arrive in America", 1620),
    ("Did", "the Battle of Hastings", "take place", 1066), ("Was", "the United States Constitution", "signed", 1787),
    ("Did", "the Louisiana Purchase", "take place", 1803), ("Did", "the Watergate break-in", "take place", 1972),
]


# ---------------------------------------------------------------- generators
def _capitals(b: _Builder, rng: random.Random) -> None:
    countries = list(_COUNTRIES)[:104]
    rng.shuffle(countries)
    for i in range(0, len(countries), 2):
        (c1, capital1), (c2, capital2) = countries[i], countries[i + 1]
        block = f"cap:block{i // 2}"
        pairs = [(capital1, c1, True), (capital2, c2, True), (capital1, c2, False), (capital2, c1, False)]
        for city, country, ok in pairs:
            b.add("capitals", "geography", block, f"Is {city} the capital of {country}?", ok)
            if i < 24:
                b.add("capitals_city", "geography", block, f"Is {city} the capital city of {country}?", ok)
            elif i < 48:
                b.add("capitals_stmt", "geography", block, f"The capital of {country} is {city}.", ok)


def _animals(b: _Builder, rng: random.Random) -> None:
    wrong = []
    for cls, words in _ANIMAL_CLASSES.items():
        for animal in words.split():
            b.add("animal_class", "animals", animal,
                  f"Is {_a(animal)} {animal} {a_class(cls)}?", True)
            wrong.append(animal)
            b.add("animal_class", "animals", animal,
                  f"Is {_a(animal)} {animal} {a_class(_WRONG_CLASS[cls])}?", False)
    for animal in rng.sample(wrong, 24):
        cls = next(c for c, w in _ANIMAL_CLASSES.items() if animal in w.split())
        b.add("animal_class_b", "animals", animal, f"Is the {animal} classified as {a_class(cls)}?", True)
        b.add("animal_class_b", "animals", animal,
              f"Is the {animal} classified as {a_class(_WRONG_CLASS[cls])}?", False)
    for animal in _ANIMAL_CLASSES["mammal"].split()[:24]:
        b.add("animal_eggs", "animals", animal, f"Does {_a(animal)} {animal} lay eggs?", False)
    for animal in rng.sample([w for c, ws in _ANIMAL_CLASSES.items() if c != "mammal" for w in ws.split()], 24):
        b.add("animal_eggs", "animals", animal, f"Does {_a(animal)} {animal} lay eggs?", True)
    for animal in _FLIES.split():
        b.add("animal_fly", "animals", animal, f"Can {_a(animal)} {animal} fly?", True)
    for animal in _CANNOT_FLY.split():
        b.add("animal_fly", "animals", animal, f"Can {_a(animal)} {animal} fly?", False)


def _chemistry(b: _Builder) -> None:
    for w in _ELEMENTS:
        b.add("element_is", "chemistry", w, f"Is {w} a chemical element?", True)
    for w in _NON_ELEMENTS:
        b.add("element_is", "chemistry", w, f"Is {w} a chemical element?", False)
    for w in _METALS:
        b.add("element_metal", "chemistry", w, f"Is {w} a metal?", True)
    for w in _NONMETALS:
        b.add("element_metal", "chemistry", w, f"Is {w} a metal?", False)


def _astronomy(b: _Builder) -> None:
    for p in _PLANETS:
        b.add("astro_kind", "astronomy", p, f"Is {p} a planet?", True)
        b.add("astro_kind", "astronomy", p, f"Is {p} a moon?", False)
        b.add("astro_kind", "astronomy", p, f"Is {p} a star?", False)
        b.add("astro_rings", "astronomy", p, f"Does {p} have rings?", p in _RINGED)
    for m in _MOONS:
        b.add("astro_kind", "astronomy", m, f"Is {m} a planet?", False)
        b.add("astro_kind", "astronomy", m, f"Is {m} a moon?", True)
        b.add("astro_kind", "astronomy", m, f"Is {m} a star?", False)
    b.add("astro_kind", "astronomy", "the Sun", "Is the Sun a planet?", False)
    b.add("astro_kind", "astronomy", "the Sun", "Is the Sun a moon?", False)
    b.add("astro_kind", "astronomy", "the Sun", "Is the Sun a star?", True)
    for body in [*_PLANETS, *_MOONS, "the Sun"]:
        b.add("astro_solar", "astronomy", body, f"Is {body} in the Solar System?", True)


def _numbers(b: _Builder, rng: random.Random) -> None:
    for n in sorted(rng.sample(range(2, 100), 35) + rng.sample(range(100, 1000), 35)):
        b.add("num_even_odd", "arithmetic", str(n), f"Is {n} an even number?", n % 2 == 0)
        b.add("num_even_odd", "arithmetic", str(n), f"Is {n} an odd number?", n % 2 == 1)
    divisors = (3, 4, 5, 6, 7, 9)
    candidates = [n for n in range(10, 300)
                  if any(n % d == 0 for d in divisors) and any(n % d for d in divisors)]
    for n in sorted(rng.sample(candidates, 60)):
        d_true = rng.choice([d for d in divisors if n % d == 0])
        d_false = rng.choice([d for d in divisors if n % d])
        b.add("num_divisible", "arithmetic", str(n), f"Is {n} divisible by {d_true}?", True)
        b.add("num_divisible", "arithmetic", str(n), f"Is {n} divisible by {d_false}?", False)
    for i in range(40):
        a, c = sorted(rng.sample(range(2, 1000), 2))
        b.add("num_greater", "arithmetic", f"num:block{i}", f"Is {a} greater than {c}?", False)
        b.add("num_greater", "arithmetic", f"num:block{i}", f"Is {c} greater than {a}?", True)


def _words(b: _Builder, rng: random.Random) -> None:
    for w in _COLORS:
        b.add("word_color", "language", w, f"Is the word {w} a color?", True)
    for w in _NON_COLORS:
        b.add("word_color", "language", w, f"Is the word {w} a color?", False)
    for w in _VERBS:
        b.add("word_verb", "language", w, f"Is the word {w} a verb?", True)
    for w in _NON_VERBS:
        b.add("word_verb", "language", w, f"Is the word {w} a verb?", False)
    for w in _STARTS:
        other = rng.choice([c for c in "abcdefghijklmnopqrstuvwxyz" if c != w[0]])
        b.add("word_starts", "language", w,
              f"Does the word {w} start with the letter {w[0].upper()}?", True)
        b.add("word_starts", "language", w,
              f"Does the word {w} start with the letter {other.upper()}?", False)
    for w in _ANIMAL_WORDS:
        b.add("word_animal", "language", w, f"Is {_a(w)} {w} an animal?", True)
    for w in _NON_ANIMAL_WORDS:
        b.add("word_animal", "language", w, f"Is {_a(w)} {w} an animal?", False)


def _people(b: _Builder) -> None:
    for role, names in _PEOPLE.items():
        for name in names:
            b.add(f"people_{role}", "people", name, f"Was {name} {_ROLE_PHRASE[role]}?", True)
            b.add(f"people_{role}", "people", name,
                  f"Was {name} {_ROLE_PHRASE[_FALSE_ROLE[role]]}?", False)


def _events(b: _Builder, rng: random.Random) -> None:
    offsets = (1, -10, 100, -1, 10, -100)
    for i, (aux, subject, verb, year) in enumerate(_EVENTS):
        false_year = year + offsets[i % len(offsets)]
        b.add("events", "events", subject, f"{aux} {subject} {verb} in {year}?", True)
        b.add("events", "events", subject, f"{aux} {subject} {verb} in {false_year}?", False)


def build_templates(seed: int = 0) -> list[Item]:
    rng = random.Random(seed)
    b = _Builder()
    _capitals(b, rng)
    _animals(b, rng)
    _chemistry(b)
    _astronomy(b)
    _numbers(b, rng)
    _words(b, rng)
    _people(b)
    _events(b, rng)
    return b.items


# ---------------------------------------------------------------- I/O
_STOP = frozenset("is are was were do does did the a an of in on at to than that it true and or with by from "
                  "for have has can able all most mostly known as located still number exactly typically "
                  "without any be been being".split())


def token_groups(questions: list[dict[str, object]]) -> list[str]:
    """Connected components of the shares-a-content-word graph (for hand-written data)."""
    toks = [{t for t in re.findall(r"[a-z]+", str(q["question"]).lower()) if t not in _STOP and len(t) >= 3}
            for q in questions]
    parent = list(range(len(questions)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(len(questions)):
        for j in range(i + 1, len(questions)):
            if toks[i] & toks[j]:
                parent[find(i)] = find(j)
    return [f"g{find(i)}" for i in range(len(questions))]


def handwritten_items(questions: list[dict[str, object]]) -> list[Item]:
    """The hand-written questions.json, with groups inferred from shared words."""
    groups = token_groups(questions)
    return [Item(id=f"handwritten/{i}", question=str(q["question"]), answer=bool(q["answer"]),
                 category="handwritten", template="handwritten", group=g)
            for i, (q, g) in enumerate(zip(questions, groups))]


def load_items(path: Path) -> list[Item]:
    items: list[Item] = json.loads(path.read_text())
    return items


def write_items(items: list[Item], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(items, ensure_ascii=False, indent=1) + "\n")


def summarize(items: list[Item]) -> dict[str, dict[str, int]]:
    """category -> {n, true} for the whole set."""
    out: dict[str, dict[str, int]] = {}
    for it in items:
        d = out.setdefault(it["category"], {"n": 0, "true": 0})
        d["n"] += 1
        d["true"] += it["answer"]
    return out


def main() -> None:
    """Regenerate data/templates.json (deterministic)."""
    import argparse

    parser = argparse.ArgumentParser(description="Generate template questions")
    parser.add_argument("--out", type=Path, default=Path("data/templates.json"))
    args = parser.parse_args()
    items = build_templates()
    write_items(items, args.out)
    print(f"wrote {len(items)} items to {args.out}")


if __name__ == "__main__":
    main()
