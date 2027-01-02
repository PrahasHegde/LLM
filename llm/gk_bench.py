"""Simple general-knowledge (GK) benchmark for small chat models.

Two hand-written splits of 40 easy questions each: ``dev`` (used for decisions while
building the QA fine-tune) and ``test`` (written before any QA training, scored only at
the end). Each item has accepted answer substrings for scoring a generated reply, plus a
statement prefix, the correct continuation and 3 distractors for a likelihood probe.

* :func:`generation_accuracy` -- greedy chat reply contains an accepted answer.
* :func:`probe_accuracy` -- the correct continuation of a plain-text statement is the most
  likely of 4 (chance 25%). It measures whether the fact is in the weights at all,
  independent of the chat format, so it is an upper-bound guide for what fine-tuning on
  answer *format* can surface.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Sequence

import torch

from llm.inference import chat_ids, chat_stop_ids, stream_text


@dataclass(frozen=True)
class Item:
    question: str
    accepted: tuple[str, ...]
    prefix: str
    correct: str
    distractors: tuple[str, str, str]


def _items(rows: list[tuple]) -> list[Item]:
    return [Item(q, tuple(a), p, c, tuple(d)) for q, a, p, c, d in rows]


DEV = _items([
    ("What is the capital of France?", ["paris"], "The capital of France is", "Paris", ["London", "Berlin", "Madrid"]),
    ("What is the capital of Japan?", ["tokyo"], "The capital of Japan is", "Tokyo", ["Beijing", "Seoul", "Osaka"]),
    ("What is the capital of Italy?", ["rome"], "The capital of Italy is", "Rome", ["Milan", "Paris", "Venice"]),
    ("What is the capital of Germany?", ["berlin"], "The capital of Germany is", "Berlin", ["Munich", "Vienna", "Paris"]),
    ("What is the capital of India?", ["delhi"], "The capital of India is", "New Delhi", ["Mumbai", "Kolkata", "Chennai"]),
    ("What is the capital of the United States?", ["washington"], "The capital of the United States is", "Washington", ["New York", "Chicago", "Boston"]),
    ("What is the largest planet in our solar system?", ["jupiter"], "The largest planet in our solar system is", "Jupiter", ["Saturn", "Earth", "Mars"]),
    ("Which planet is known as the Red Planet?", ["mars"], "The planet known as the Red Planet is", "Mars", ["Venus", "Jupiter", "Mercury"]),
    ("What planet do we live on?", ["earth"], "The planet we live on is called", "Earth", ["Mars", "Venus", "Jupiter"]),
    ("How many continents are there?", ["seven", "7"], "The number of continents on Earth is", "seven", ["five", "nine", "twelve"]),
    ("How many days are in a week?", ["seven", "7"], "The number of days in a week is", "seven", ["five", "ten", "six"]),
    ("How many legs does a spider have?", ["eight", "8"], "A spider has", "eight legs", ["six legs", "four legs", "ten legs"]),
    ("What is the chemical symbol for water?", ["h2o", "h₂o"], "The chemical formula for water is", "H2O", ["CO2", "NaCl", "O2"]),
    ("What gas do plants absorb from the air?", ["carbon dioxide", "co2"], "Plants absorb from the air a gas called", "carbon dioxide", ["oxygen", "helium", "nitrogen"]),
    ("What gas do humans need to breathe?", ["oxygen"], "To survive, humans need to breathe", "oxygen", ["helium", "carbon dioxide", "hydrogen"]),
    ("Who wrote Romeo and Juliet?", ["shakespeare"], "Romeo and Juliet was written by", "William Shakespeare", ["Charles Dickens", "Mark Twain", "Jane Austen"]),
    ("Who painted the Mona Lisa?", ["leonardo", "da vinci"], "The Mona Lisa was painted by", "Leonardo da Vinci", ["Pablo Picasso", "Vincent van Gogh", "Michelangelo"]),
    ("Who was the first president of the United States?", ["washington"], "The first president of the United States was", "George Washington", ["Abraham Lincoln", "Thomas Jefferson", "John Adams"]),
    ("Who developed the theory of relativity?", ["einstein"], "The theory of relativity was developed by", "Albert Einstein", ["Isaac Newton", "Charles Darwin", "Nikola Tesla"]),
    ("Who proposed the theory of evolution by natural selection?", ["darwin"], "The theory of evolution by natural selection was proposed by", "Charles Darwin", ["Albert Einstein", "Isaac Newton", "Louis Pasteur"]),
    ("What is the largest ocean on Earth?", ["pacific"], "The largest ocean on Earth is the", "Pacific Ocean", ["Atlantic Ocean", "Indian Ocean", "Arctic Ocean"]),
    ("What is the longest river in the world?", ["nile", "amazon"], "The longest river in the world is the", "Nile", ["Thames", "Danube", "Mississippi"]),
    ("What is the tallest mountain in the world?", ["everest"], "The tallest mountain in the world is Mount", "Everest", ["Kilimanjaro", "Fuji", "Olympus"]),
    ("What is the largest country by area?", ["russia"], "The largest country in the world by area is", "Russia", ["China", "Brazil", "Australia"]),
    ("What is the freezing point of water in Celsius?", ["0", "zero"], "In degrees Celsius, water freezes at", "0 degrees", ["100 degrees", "50 degrees", "10 degrees"]),
    ("What is the boiling point of water in Celsius?", ["100"], "In degrees Celsius, water boils at", "100 degrees", ["0 degrees", "50 degrees", "200 degrees"]),
    ("What is the closest star to Earth?", ["sun"], "The closest star to Earth is the", "Sun", ["Moon", "Sirius", "North Star"]),
    ("What is the natural satellite of Earth called?", ["moon"], "Earth's natural satellite is the", "Moon", ["Sun", "Mars", "Venus"]),
    ("What is the largest mammal?", ["blue whale"], "The largest mammal on Earth is the", "blue whale", ["elephant", "giraffe", "shark"]),
    ("What is the fastest land animal?", ["cheetah"], "The fastest land animal is the", "cheetah", ["lion", "horse", "elephant"]),
    ("What organ pumps blood through the body?", ["heart"], "The organ that pumps blood through the body is the", "heart", ["liver", "lungs", "brain"]),
    ("How many bones are in the adult human body?", ["206"], "The adult human body has", "206 bones", ["100 bones", "500 bones", "50 bones"]),
    ("What language is spoken in Brazil?", ["portuguese"], "The official language of Brazil is", "Portuguese", ["Spanish", "English", "French"]),
    ("What currency is used in Japan?", ["yen"], "The currency of Japan is the", "yen", ["dollar", "euro", "peso"]),
    ("In which country are the pyramids of Giza?", ["egypt"], "The pyramids of Giza are in", "Egypt", ["Mexico", "Greece", "India"]),
    ("What is 2 plus 2?", ["4", "four"], "Two plus two equals", "four", ["five", "three", "six"]),
    ("What is 10 times 10?", ["100", "hundred"], "Ten times ten equals", "one hundred", ["twenty", "one thousand", "ten"]),
    ("What is the hardest natural substance?", ["diamond"], "The hardest natural substance is", "diamond", ["gold", "iron", "glass"]),
    ("What color is the sky on a clear day?", ["blue"], "On a clear day the sky is", "blue", ["green", "red", "yellow"]),
    ("Who was the first person to walk on the Moon?", ["armstrong"], "The first person to walk on the Moon was", "Neil Armstrong", ["Buzz Aldrin", "Yuri Gagarin", "John Glenn"]),
])

TEST = _items([
    ("What is the capital of Spain?", ["madrid"], "The capital of Spain is", "Madrid", ["Barcelona", "Lisbon", "Rome"]),
    ("What is the capital of the United Kingdom?", ["london"], "The capital of the United Kingdom is", "London", ["Manchester", "Dublin", "Paris"]),
    ("What is the capital of China?", ["beijing"], "The capital of China is", "Beijing", ["Shanghai", "Tokyo", "Hong Kong"]),
    ("What is the capital of Russia?", ["moscow"], "The capital of Russia is", "Moscow", ["Saint Petersburg", "Kiev", "Warsaw"]),
    ("What is the capital of Egypt?", ["cairo"], "The capital of Egypt is", "Cairo", ["Alexandria", "Baghdad", "Tunis"]),
    ("What is the capital of Canada?", ["ottawa"], "The capital of Canada is", "Ottawa", ["Toronto", "Vancouver", "Montreal"]),
    ("Which planet is closest to the Sun?", ["mercury"], "The planet closest to the Sun is", "Mercury", ["Venus", "Earth", "Neptune"]),
    ("Which planet is famous for its rings?", ["saturn"], "The planet famous for its rings is", "Saturn", ["Mars", "Mercury", "Venus"]),
    ("How many planets are in our solar system?", ["eight", "8"], "The number of planets in our solar system is", "eight", ["five", "twelve", "twenty"]),
    ("How many months are in a year?", ["twelve", "12"], "The number of months in a year is", "twelve", ["ten", "eight", "fifteen"]),
    ("How many hours are in a day?", ["24", "twenty-four", "twenty four"], "The number of hours in a day is", "24", ["12", "10", "60"]),
    ("How many legs does an insect have?", ["six", "6"], "An insect has", "six legs", ["eight legs", "four legs", "ten legs"]),
    ("What is the chemical symbol for gold?", ["au"], "The chemical symbol for gold is", "Au", ["Go", "Ag", "Fe"]),
    ("What gas do plants release during photosynthesis?", ["oxygen"], "During photosynthesis, plants release", "oxygen", ["carbon dioxide", "helium", "methane"]),
    ("What is the most abundant gas in Earth's atmosphere?", ["nitrogen"], "The most abundant gas in Earth's atmosphere is", "nitrogen", ["oxygen", "hydrogen", "helium"]),
    ("Who wrote Hamlet?", ["shakespeare"], "Hamlet was written by", "William Shakespeare", ["Charles Dickens", "Leo Tolstoy", "Homer"]),
    ("Who discovered penicillin?", ["fleming"], "Penicillin was discovered by", "Alexander Fleming", ["Louis Pasteur", "Marie Curie", "Isaac Newton"]),
    ("Who formulated the laws of motion and universal gravitation?", ["newton"], "The laws of motion and universal gravitation were formulated by", "Isaac Newton", ["Albert Einstein", "Galileo Galilei", "Charles Darwin"]),
    ("Who invented the telephone?", ["bell"], "The telephone was invented by", "Alexander Graham Bell", ["Thomas Edison", "Nikola Tesla", "Henry Ford"]),
    ("Who was the 16th president of the United States?", ["lincoln"], "The 16th president of the United States was", "Abraham Lincoln", ["George Washington", "Theodore Roosevelt", "John Kennedy"]),
    ("What is the largest desert in Africa?", ["sahara"], "The largest desert in Africa is the", "Sahara", ["Gobi", "Kalahari", "Mojave"]),
    ("What is the smallest continent?", ["australia", "oceania"], "The smallest continent is", "Australia", ["Europe", "Asia", "Africa"]),
    ("On which continent is Kenya?", ["africa"], "Kenya is a country in", "Africa", ["Asia", "Europe", "South America"]),
    ("What is the largest continent?", ["asia"], "The largest continent is", "Asia", ["Africa", "Europe", "Australia"]),
    ("What is the chemical formula for table salt?", ["nacl"], "The chemical formula for table salt is", "NaCl", ["H2O", "CO2", "KCl"]),
    ("At what temperature in Fahrenheit does water freeze?", ["32"], "In degrees Fahrenheit, water freezes at", "32 degrees", ["0 degrees", "100 degrees", "212 degrees"]),
    ("What star is at the center of our solar system?", ["sun"], "The star at the center of our solar system is the", "Sun", ["Moon", "Polaris", "Sirius"]),
    ("What force pulls objects toward the Earth?", ["gravity", "gravit"], "The force that pulls objects toward the Earth is", "gravity", ["magnetism", "friction", "electricity"]),
    ("What is the tallest animal?", ["giraffe"], "The tallest animal in the world is the", "giraffe", ["elephant", "horse", "camel"]),
    ("What animal is known as the king of the jungle?", ["lion"], "The animal known as the king of the jungle is the", "lion", ["tiger", "elephant", "gorilla"]),
    ("Which organ do humans use to breathe?", ["lung"], "Humans breathe using their", "lungs", ["kidneys", "liver", "stomach"]),
    ("What is the largest organ of the human body?", ["skin"], "The largest organ of the human body is the", "skin", ["heart", "brain", "stomach"]),
    ("What language is spoken in Mexico?", ["spanish"], "The main language of Mexico is", "Spanish", ["Portuguese", "English", "French"]),
    ("What is the currency of the United States?", ["dollar"], "The currency of the United States is the", "dollar", ["euro", "pound", "yen"]),
    ("In which city is the Eiffel Tower?", ["paris"], "The Eiffel Tower is in", "Paris", ["London", "Rome", "New York"]),
    ("What is 5 plus 3?", ["8", "eight"], "Five plus three equals", "eight", ["seven", "nine", "six"]),
    ("What is 6 times 7?", ["42", "forty-two", "forty two"], "Six times seven equals", "forty-two", ["thirty-six", "forty-nine", "fifty-six"]),
    ("What metal is liquid at room temperature?", ["mercury"], "The metal that is liquid at room temperature is", "mercury", ["iron", "gold", "copper"]),
    ("What color do you get by mixing blue and yellow?", ["green"], "Mixing blue and yellow paint gives", "green", ["purple", "orange", "red"]),
    ("Who was the first person to travel into space?", ["gagarin"], "The first person to travel into space was", "Yuri Gagarin", ["Neil Armstrong", "John Glenn", "Alan Shepard"]),
])

SPLITS = {"dev": DEV, "test": TEST}

_STOP = {"what", "which", "who", "whom", "is", "are", "was", "the", "a", "an", "of", "in", "on", "to", "do", "does",
         "did", "how", "many", "for", "by", "and", "our", "called", "known", "as", "at", "you", "get", "use"}


def content_words(text: str) -> frozenset[str]:
    """Lower-cased word set without question/function words (for decontamination)."""
    return frozenset(w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP)


def is_contaminated(question: str, items: Sequence[Item], threshold: float = 0.5) -> bool:
    """True if ``question`` has content-word Jaccard >= ``threshold`` with any benchmark question."""
    q = content_words(question)
    if not q:
        return False
    for it in items:
        b = content_words(it.question)
        if b and len(q & b) / len(q | b) >= threshold:
            return True
    return False


def is_correct(reply: str, item: Item) -> bool:
    """A reply is correct if it contains any accepted answer (case-insensitive)."""
    r = reply.lower()
    return any(a in r for a in item.accepted)


@torch.no_grad()
def _continuation_logprob(model, tok, prefix: str, cont: str, device) -> float:
    p = tok.encode_ordinary(prefix)
    c = tok.encode_ordinary(" " + cont)
    x = torch.tensor([p + c], device=device)
    logits, _ = model(x)
    lp = torch.log_softmax(logits[0, :-1].float(), -1)
    tgt = x[0, 1:]
    return lp[len(p) - 1:].gather(1, tgt[len(p) - 1:, None]).sum().item()


def probe_accuracy(model, tok, items: Sequence[Item], device="cpu") -> float:
    """Fraction of items whose correct continuation has the highest total log-prob of 4."""
    hits = 0
    for it in items:
        scores = [_continuation_logprob(model, tok, it.prefix, a, device) for a in (it.correct, *it.distractors)]
        hits += int(max(range(4), key=scores.__getitem__) == 0)
    return hits / len(items)


def generation_accuracy(model, tok, items: Sequence[Item], system: str = "", max_new_tokens: int = 40,
                        user_fn: Callable[[str], str] | None = None) -> tuple[float, list[tuple[str, bool, str]]]:
    """Greedy chat reply for each question; returns accuracy and (question, correct, reply) rows.

    ``user_fn`` maps a question to the user message (e.g. retrieved passages + question for RAG).
    """
    rows = []
    for it in items:
        user = user_fn(it.question) if user_fn else it.question
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        reply = "".join(stream_text(model, tok, chat_ids(tok, msgs), max_new_tokens, chat_stop_ids(tok),
                                    0.0, None, 1.0)).strip()
        rows.append((it.question, is_correct(reply, it), reply))
    return sum(r[1] for r in rows) / len(rows), rows
