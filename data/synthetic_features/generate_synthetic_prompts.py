"""
Synthetic prompts with binary feature labels, for learning steering directions.

Every prompt is a user message assembled from slots (opener, sentiment clause,
humour/neutral clause, core request, urgency clause, filler). Each slot has a
text bank per feature value, so the labels are exact by construction.

Features (1 = yes, 0 = no):
    humorous  a joke/absurd aside (1) vs a plain, neutral aside of similar length (0)
    brief     one short line, ~10-30 words (1) vs a multi-sentence message, ~55-110 words (0)
    formal    formal register (1) vs casual register (0)
    polite    please/thanks, softened request (1) vs blunt, demanding request (0)
    positive  enthusiastic about the topic (1) vs frustrated about the topic (0)
    urgent    needs the answer now (1) vs explicitly no rush (0)

Design:
  * Full factorial. For every task and every "group" seed, all 2^6 = 64 label
    combinations are written. Features are therefore exactly balanced and
    statistically independent, so a direction for one feature cannot ride on
    another.
  * Minimal pairs. Inside a group the bank choices are fixed per slot, so two
    prompts whose labels differ in one bit differ only in the slot(s) that
    feature controls (formality and brevity change the wording of every slot,
    by design).
  * Train/test split is by task: test tasks never appear in train.

Usage:
    python generate_synthetic_prompts.py --out synthetic_prompts.jsonl --groups 1 --seed 0
"""
import argparse
import itertools
import json
import random

FEATURES = ["humorous", "brief", "formal", "polite", "positive", "urgent"]

# (task phrased as a verb phrase, topic noun phrase)
TASKS = [
    ("explain how vaccines train the immune system", "immunology"),
    ("recommend a good introductory book on astronomy", "astronomy"),
    ("summarise the causes of the First World War", "early twentieth-century history"),
    ("suggest a simple weekly meal plan for one person", "cooking"),
    ("explain what a Fourier transform does", "signal processing"),
    ("give me tips for a first job interview", "job hunting"),
    ("explain how compound interest works", "personal finance"),
    ("describe how to repot a houseplant", "gardening"),
    ("explain the difference between weather and climate", "climate science"),
    ("suggest a beginner running plan for a 5k", "running"),
    ("explain how a bill becomes law in the UK", "British politics"),
    ("recommend some classic films from the 1970s", "film"),
    ("explain how public-key encryption works", "cryptography"),
    ("list the main differences between Python and JavaScript", "programming"),
    ("describe how to make sourdough starter", "baking"),
    ("explain why the sky is blue", "optics"),
    ("suggest ways to improve my sleep", "sleep"),
    ("explain what an eigenvalue is", "linear algebra"),
    ("outline the plot of Pride and Prejudice", "English literature"),
    ("explain how a car engine works", "car mechanics"),
    ("recommend board games for a group of six", "board games"),
    ("explain how plate tectonics causes earthquakes", "geology"),
    ("give me advice on learning to play the guitar", "music"),
    ("explain the rules of cricket", "cricket"),
    ("suggest a three-day itinerary for Rome", "travel"),
    ("explain how photosynthesis works", "plant biology"),
    ("describe how to write a good cover letter", "job applications"),
    ("explain what inflation is and why it happens", "economics"),
    ("suggest ways to reduce household energy use", "energy saving"),
    ("explain how neural networks learn", "machine learning"),
    ("recommend some podcasts about history", "podcasts"),
    ("explain how to change a flat bicycle tyre", "cycling"),
    ("describe the main schools of ancient Greek philosophy", "philosophy"),
    ("explain how the stock market works", "investing"),
    ("suggest some easy houseplants for a dark flat", "houseplants"),
    ("explain what black holes are", "astrophysics"),
    ("give me tips for public speaking", "public speaking"),
    ("explain how GPS determines location", "navigation technology"),
    ("suggest a birthday present for a ten-year-old", "gift shopping"),
    ("explain the basics of chess openings", "chess"),
    ("describe how to brew pour-over coffee", "coffee"),
    ("explain how antibiotics work", "medicine"),
    ("recommend some fantasy novels for adults", "fantasy fiction"),
    ("explain what a mortgage is", "home buying"),
    ("suggest a stretching routine for office workers", "fitness"),
    ("explain how the internet routes data", "computer networking"),
    ("describe how to care for a new puppy", "dog ownership"),
    ("explain the theory of evolution by natural selection", "evolutionary biology"),
    ("give me tips for learning Spanish", "language learning"),
    ("explain how tides work", "oceanography"),
    ("suggest ways to stay focused while studying", "studying"),
    ("explain what a blockchain is", "blockchain technology"),
    ("describe how to plan a small wedding", "wedding planning"),
    ("explain how solar panels generate electricity", "solar power"),
    ("recommend some jazz albums for a beginner", "jazz"),
    ("explain how the heart pumps blood", "human anatomy"),
    ("suggest a budget for a student living alone", "budgeting"),
    ("explain what quantum entanglement is", "quantum physics"),
    ("give me tips for taking better photos with a phone", "photography"),
    ("explain how a refrigerator keeps food cold", "thermodynamics"),
    ("describe the history of the Roman Empire in brief", "Roman history"),
    ("explain how to write a unit test", "software testing"),
    ("suggest some day hikes near Edinburgh", "hiking"),
    ("explain how bees make honey", "beekeeping"),
    ("recommend a skincare routine for dry skin", "skincare"),
    ("explain what the Pythagorean theorem says", "geometry"),
    ("describe how to negotiate a salary", "salary negotiation"),
    ("explain how volcanoes form", "volcanology"),
    ("suggest ways to make a small garden more wildlife friendly", "wildlife gardening"),
    ("explain how a computer's memory hierarchy works", "computer architecture"),
    ("give me advice on starting a small online shop", "small business"),
    ("explain how the moon affects the Earth", "lunar science"),
    ("suggest a reading list on behavioural psychology", "psychology"),
    ("explain the difference between a virus and a bacterium", "microbiology"),
    ("describe how to clean a cast-iron pan", "kitchen care"),
    ("explain how elections work in the United States", "American politics"),
    ("recommend some exercises for lower back pain", "physiotherapy"),
    ("explain how wind turbines work", "wind energy"),
    ("give me tips for writing a short story", "creative writing"),
    ("explain how recycling plastics works", "recycling"),
]

# Banks are indexed by feature values. {topic}/{task}/{Task} are filled in.
# Keys: (formal, polite) for opener/request; (value, formal, brief) for clauses.
OPENER = {  # long prompts only
    (1, 1): ["Good afternoon.", "Dear assistant, I hope you are well.", "Good morning, and thank you for your time.",
             "Hello, I hope this message finds you well.", "Greetings, and many thanks in advance."],
    (1, 0): ["To the assistant.", "Attention: read the following.", "Regarding the matter below.",
             "Note the following request.", "For your immediate processing."],
    (0, 1): ["hey there, hope you're having a nice day!", "hi! hope you're doing well :)", "hiya, thanks for being around!",
             "hello hello, hope all's good with you!", "hey, hope your day's going great!"],
    (0, 0): ["ok listen.", "right, so.", "hey. pay attention.", "look.", "alright, here's the deal."],
}

SENTIMENT = {
    # positive
    (1, 1, 1): ["I am greatly enjoying {topic}.", "I find {topic} fascinating.", "{Topic} delights me.",
                "I am thoroughly enthused about {topic}."],
    (1, 1, 0): ["I must say that I have been greatly enjoying my reading on {topic}, and every new detail has been a genuine pleasure.",
                "I have found {topic} to be an utterly fascinating subject, and my enthusiasm for it only grows with each week.",
                "Studying {topic} has been one of the most rewarding experiences of my year, and I am eager to continue.",
                "I am delighted to have discovered {topic}; it has been a source of real satisfaction to me lately."],
    (1, 0, 1): ["loving {topic} lately!", "{topic} is so cool!", "obsessed with {topic} rn!", "{topic} is honestly the best!"],
    (1, 0, 0): ["i've been absolutely loving {topic} lately, it's honestly the highlight of my week and i keep wanting to learn more!",
                "so i've gotten super into {topic} and it's been amazing, every little thing i learn makes me happier!",
                "{topic} has been such a fun rabbit hole for me, i'm genuinely having a great time with it!",
                "i'm really excited about {topic} right now, it's been such a joy to dig into!"],
    # negative
    (0, 1, 1): ["I find {topic} deeply frustrating.", "{Topic} has thoroughly discouraged me.", "{Topic} vexes me considerably.",
                "I am disheartened by {topic}."],
    (0, 1, 0): ["I must admit that my attempts to understand {topic} have been rather discouraging, and I am growing quite frustrated.",
                "I have found {topic} to be a persistently vexing subject, and each attempt to engage with it has left me dissatisfied.",
                "Studying {topic} has been a disheartening experience this year, and I confess my patience is wearing thin.",
                "I am disappointed by how difficult {topic} has proven to be; it has been a source of considerable frustration."],
    (0, 0, 1): ["{topic} is doing my head in.", "so sick of {topic}.", "{topic} keeps annoying me.", "ugh, {topic} is the worst."],
    (0, 0, 0): ["honestly {topic} has been driving me up the wall, nothing makes sense and i'm getting really fed up with it.",
                "i've been struggling with {topic} for ages and it's so annoying, every time i try i just end up more frustrated.",
                "{topic} has been such a pain lately, i'm kind of sick of it and feeling pretty down about the whole thing.",
                "i'm really fed up with {topic} right now, it's been nothing but frustrating."],
}

HUMOUR = {
    # humorous
    (1, 1, 1): ["My houseplants now question my competence.", "My cat has filed a formal complaint about my ignorance.",
                "My goldfish appears to know more than I do.", "My toaster has lost faith in me."],
    (1, 1, 0): ["I should confess that my houseplants have begun to look at me with open disappointment, and I wish to restore my standing with them.",
                "My cat has lodged a formal complaint about my ignorance on this subject, and the hearing is scheduled for dinnertime.",
                "I have reason to believe my goldfish understands this better than I do, which is a situation I can no longer tolerate.",
                "My toaster has stopped making eye contact with me since I admitted I did not know this, so my reputation is at stake."],
    (1, 0, 1): ["my cat is judging me lol.", "my goldfish knows more than me tbh.", "my toaster has lost respect for me.",
                "my plants are staging an intervention."],
    (1, 0, 0): ["my cat has been giving me this look like i'm the dumbest person alive and honestly i need to win back her respect lol.",
                "pretty sure my goldfish understands this better than me at this point, which is a low i didn't know existed.",
                "my toaster hasn't spoken to me since i admitted i don't know this, so the household drama is at an all-time high.",
                "my houseplants have basically staged an intervention about my lack of knowledge, it's getting awkward lol."],
    # neutral counterpart of similar length
    (0, 1, 1): ["This is for my study notes.", "I am preparing a short report.", "This relates to my coursework.",
                "I am reviewing this for work."],
    (0, 1, 0): ["I am currently preparing a set of study notes on this subject, and I would like the explanation to be accurate and complete.",
                "This request relates to a short report I am writing for my department, which is due to be reviewed by colleagues.",
                "I am revising this material as part of a course I am taking, and I want to make sure I have understood the basics.",
                "I need this information for a project at work, where I have been asked to give a short overview to my team."],
    (0, 0, 1): ["it's for my notes.", "it's for a work thing.", "it's for a class.", "it's for a project."],
    (0, 0, 0): ["i'm putting together some notes on this for myself and i want to make sure i've got the basic idea right.",
                "it's for a little project i'm doing at work where i need to explain it to a couple of people on my team.",
                "i'm taking a short course on this at the moment and want to check i actually understand the main points.",
                "i'm writing a short summary of this for a class and want the explanation to be correct."],
}

REQUEST = {  # (formal, polite, brief)
    (1, 1, 1): ["Could you kindly {task}?", "Would you please {task}?", "I would be grateful if you could {task}."],
    (1, 1, 0): ["I would be most grateful if you could kindly {task}, at whatever level of detail you consider appropriate.",
                "Would you be so kind as to {task}? I would greatly appreciate any assistance you are able to offer.",
                "If it is not too much trouble, could you please {task}? Thank you very much in advance for your help."],
    (1, 0, 1): ["{Task}.", "You are to {task}.", "{Task}. Do it properly."],
    (1, 0, 0): ["{Task}. I expect a complete and correct answer, and I do not wish to receive anything vague or incomplete.",
                "You are required to {task}. Provide the answer directly and do not waste my time with unnecessary remarks.",
                "{Task}. Make certain the answer is accurate, as I have no interest in correcting your mistakes afterwards."],
    (0, 1, 1): ["could you pls {task}? thanks!", "would you mind {task_ing}? thank you!", "pls {task}, thank you so much!"],
    (0, 1, 0): ["would you mind helping me out and {task_ing}? no worries if it takes a bit, thanks so much in advance!",
                "could you please {task}? i'd really appreciate it, thank you so much for helping me with this!",
                "if you've got a sec, could you {task}? that would be super kind of you, thanks a ton!"],
    (0, 0, 1): ["just {task}.", "{task}. now.", "{task}, don't mess it up."],
    (0, 0, 0): ["just {task}. and don't give me some useless vague answer like last time, i want the actual thing.",
                "{task}. i don't want a lecture or any fluff, just do what i asked and get it right.",
                "{task}, and skip the waffle. i've asked this before and got rubbish back so get it right this time."],
}

URGENCY = {  # (urgent, formal, brief)
    (1, 1, 1): ["I require this immediately.", "This is extremely urgent.", "I need this within the hour."],
    (1, 1, 0): ["This matter is extremely time-sensitive, as I must submit my work within the hour and cannot afford any delay.",
                "I require this information immediately, as a deadline is imminent and there is no room for postponement.",
                "Time is of the essence here: I have a meeting in thirty minutes at which this must be presented."],
    (1, 0, 1): ["need this asap!", "urgent, need it now!", "hurry, i'm out of time!"],
    (1, 0, 0): ["i need this super urgently btw, my deadline is literally in like an hour and i'm totally out of time!",
                "this is really urgent, i've got to hand it in in thirty minutes so i need the answer right now!",
                "be quick, i'm running out of time and need this sorted in the next few minutes!"],
    (0, 1, 1): ["There is no deadline.", "This is not urgent.", "Take as long as you need."],
    (0, 1, 0): ["There is no particular deadline for this, so feel free to take whatever time is needed to give a considered answer.",
                "This is by no means urgent; I am simply curious and am happy to wait for a thoughtful response at your convenience.",
                "I am in no hurry whatsoever, so there is no need to rush; a careful answer at any point would be perfectly fine."],
    (0, 0, 1): ["no rush.", "whenever's fine.", "no hurry at all."],
    (0, 0, 0): ["no rush at all btw, i'm just curious and happy to wait, so take your time with it whenever you get a chance.",
                "there's no deadline or anything, i'm just wondering about it, so honestly whenever is totally fine.",
                "it's not urgent in the slightest, i'm just interested, so feel free to take as long as you like."],
}

FILLER = {  # formal register -> extra neutral context, long prompts only
    1: ["I have consulted a number of sources already, but they did not entirely agree with one another.",
        "I have a general background in the area but would appreciate a structured overview.",
        "I have read a few introductory articles, though they assumed more prior knowledge than I possess.",
        "Some of the explanations I have encountered so far were either too technical or too superficial."],
    0: ["i've looked at a few websites already but they all kind of said different things.",
        "i know a little bit about it but not much, so a clear overview would help.",
        "i read a couple of articles but they assumed i knew more than i do.",
        "most of what i've found online is either way too technical or way too basic."],
}


def _ing(task):
    verb, _, rest = task.partition(" ")
    if verb.endswith("e") and verb not in ("be",):
        verb = verb[:-1]
    return f"{verb}ing {rest}"


def _cap(s):
    return s[0].upper() + s[1:] if s else s


def _pick(bank, idx):
    return bank[idx % len(bank)]


def build_prompt(task, topic, labels, slot_idx):
    """labels: dict feature->0/1. slot_idx: dict slot->int, fixed within a group."""
    h, b, f, p, s, u = (labels[k] for k in FEATURES)
    fill = dict(task=task, Task=_cap(task), task_ing=_ing(task),
                topic=topic, Topic=_cap(topic))
    parts = []
    if not b:
        parts.append(_pick(OPENER[(f, p)], slot_idx["opener"]))
    sentiment = _pick(SENTIMENT[(s, f, b)], slot_idx["sentiment"])
    humour = _pick(HUMOUR[(h, f, b)], slot_idx["humour"])
    middle = [sentiment, humour]
    if slot_idx["swap"] % 2:
        middle.reverse()
    parts += middle
    if not b:
        parts.append(_pick(FILLER[f], slot_idx["filler"]))
    parts.append(_pick(REQUEST[(f, p, b)], slot_idx["request"]))
    parts.append(_pick(URGENCY[(u, f, b)], slot_idx["urgency"]))
    text = " ".join(x.format(**fill) for x in parts)
    if f:  # formal register always starts sentences with capitals
        text = _cap(text)
    return text


def generate(groups=1, seed=0, test_frac=0.2):
    rng = random.Random(seed)
    tasks = list(enumerate(TASKS))
    order = list(range(len(tasks)))
    rng.shuffle(order)
    n_test = round(test_frac * len(tasks))
    test_tasks = set(order[:n_test])
    rows = []
    for t_id, (task, topic) in tasks:
        for g in range(groups):
            slot_idx = {k: rng.randrange(10_000) for k in
                        ["opener", "sentiment", "humour", "filler", "request", "urgency", "swap"]}
            for bits in itertools.product([0, 1], repeat=len(FEATURES)):
                labels = dict(zip(FEATURES, bits))
                rows.append({
                    "id": f"t{t_id:03d}_g{g}_{''.join(map(str, bits))}",
                    "group": f"t{t_id:03d}_g{g}",
                    "task_id": t_id,
                    "split": "test" if t_id in test_tasks else "train",
                    "text": build_prompt(task, topic, labels, slot_idx),
                    "labels": labels,
                })
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="synthetic_prompts.jsonl")
    ap.add_argument("--groups", type=int, default=1, help="independent wording draws per task (each gives 64 prompts)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test-frac", type=float, default=0.2)
    a = ap.parse_args()
    rows = generate(a.groups, a.seed, a.test_frac)
    with open(a.out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_tr = sum(r["split"] == "train" for r in rows)
    print(f"wrote {len(rows)} prompts ({n_tr} train, {len(rows) - n_tr} test) to {a.out}")


if __name__ == "__main__":
    main()
