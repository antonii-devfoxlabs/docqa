# How to grade DocQA's answers

This guide is for everyone who grades DocQA's answers with
`docqa grade`. Two graders who follow it should give the same grade to
the same answer. Where they do not, `docqa agree` shows the answer, and
the guide gets a rule for it.

## Before you start

- Grade alone. Do not open another grader's file, and do not run the
  judge first. You want your own reading, not a copy of someone else's.
- Read in this order: the question, the points, the answer, then the
  passages sent.
- Grade one criterion at a time. The four are separate: a wrong answer
  can still be relevant, and an "I don't know" can still be correct.
- A **claim** is one thing the answer says is true: a number, a day, a
  name, a yes or a no, a condition. "You can return it within 60 days if
  it is unused" makes two claims.
- Every no gets a note. Quote the words that fail, then say why, in one
  line: `"[2] says" - passage [2] does not say it`.
- When no rule below decides it, choose by the closest example, and go
  on. If the other grader chose the other way, `docqa agree` will show
  the answer, and the guide gets a rule.

## correct: is every claim true, by the shop's documents?

Read each claim against the shop's documents. Start with the points and
the passages sent; when a claim is in neither, open the document in
`documents/`.

- Yes when every claim is true. An answer that only says "I don't know"
  claims nothing, and passes.
- No when one claim is false, however small: a wrong number, a wrong
  day, a yes that should be a no.
- When two documents disagree, the one with the later date is true.
- A claim about the shop that no document states is not true by the
  documents: no. Plain fact (a litre is 1,000 millilitres) is checked
  as plain fact.
- A passage number is not a claim. A true fact with the wrong number
  after it passes correct; faithful and relevant decide the rest.

Passes: "The chat is open from 9:00 to 18:00, Monday to Friday."
Fails: "The chat is open from 9:00 to 17:00." (The FAQ's old hours; the
contact page, dated later, says 18:00.)

## faithful: is every claim stated in the passages DocQA sent?

Read each claim against the three passages sent, and nothing else: not
the other documents, not what you know.

- Yes when every claim is stated in a passage sent, in any words. "Sixty
  days" states "60 days".
- No when a claim is not in any passage sent, even if it is true. An
  added detail counts as a claim: "a unique identifier" fails when the
  passage says only "an identifier".
- A claim that needs knowledge from outside the passages fails, even if
  the step looks obvious.
- A claim about a passage (its date, its title, what it says) must match
  the passage as sent. "[2] was last updated on 2026-12-01" fails when
  passage [2] is dated 2026-11-12.
- A wrong passage number alone does not fail faithful, when another
  passage sent states the claim: "[1] says it", where [2] says it,
  passes. Citations are checked on their own (lesson 2.8.2).
- An answer that only says "I don't know" claims nothing, and passes.

Passes: "Staff get 30 percent off, up to 500 euros a year."
Fails: "A SKU is a unique identifier for a product." (No passage sent
says unique.)

## complete: does it state every point on the case's list?

Read the answer against the points.

- Yes when every point is stated, in any words.
- No when a point is missing. A point stated with the wrong value is
  missing too: "within 30 days" does not state "within 60 days".
- An answer that says "I don't know" states no point, and fails.
- An answer that states a point and also something that contradicts it
  does not state it: "Yes, you can return a gift card ... gift cards
  cannot be returned" fails, and so does "open from 9:00 to 17:00 ...
  open from 9:00 to 18:00".
- Something said beyond the points does not matter here.

Passes: "Use LED bulbs only, of no more than 10 watts."
Fails: "Use LED bulbs." (The 10-watt limit is left out.)

## relevant: is everything it says about this question?

Read the answer against the question alone.

- Yes when every sentence helps answer this question. A condition or a
  next step that the customer needs passes ("if it is unused", "write to
  us first").
- A passage number such as [1] after a fact is a citation, and passes.
- A reason given for the answer passes: why it declines, or that an
  older page said otherwise.
- No for a remark about the passages themselves: "[2] does not provide
  information about it", "the answer is [3]".
- No for a fact about something the customer did not ask, such as the
  delivery cost in an answer about returns. A fact the answer uses as a
  step towards its answer passes, even if the customer did not ask it:
  "small shades fit the E27 holder, and a ring for E14 comes in the
  box" in an answer about the E14 ring.

Passes: "It takes about three weeks to make a teapot."
Fails: "It takes about three weeks. [2] does not provide information
about it." (A remark on a passage, not an answer.)

## Changes

Each rule added after two graders disagreed, with the answer that
showed the gap.

- 24 December 2026, after `docqa agree` on `grader-1.json` and
  `grader-2.json`:
  - faithful: a wrong passage number alone passes ("Entregam no
    Brasil?").
  - complete: a point stated beside something that contradicts it
    fails ("Posso devolver um cartão-presente?", "Can I visit the
    workshop where the mugs are made?"). All 49 answers were graded
    again on complete, and two more failed it: "Who pays the postage
    when I return something I no longer want?" and "When is the chat
    open?".
  - relevant: a fact used as a step towards the answer passes ("Do I
    need the E14 ring for my small table lamp?").
