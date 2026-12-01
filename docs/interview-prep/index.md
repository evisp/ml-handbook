# Interview prep

<span class="badge badge--level">Review</span>
<span class="badge">Answers hidden until you want them</span>
<span class="badge">Grows with the course</span>

Questions you will actually be asked, with answers you can check on your own.
Use it to revise a module the week you finish it, and again before an
interview.

## What this is, and what it is not

Every tutorial page ends with questions to sit with. Those have no answers on
purpose, because they are for arguing about in class.

This section is the opposite. The answers are here, hidden behind a click, so
you can test yourself when there is nobody around to argue with. The questions
also cross pages, because interviews do. Nobody asks you to explain the
Clustering page. They ask what you would do with 500 columns and 200 rows, and
answering that needs four pages at once.

## The map

<svg viewBox="0 0 680 216" role="img" aria-labelledby="ivm-t ivm-d" style="width:100%;height:auto;margin:1.2rem 0;font-family:var(--md-text-font-family, system-ui, sans-serif)">
<title id="ivm-t">The six stages of a machine learning project, used as a map of this section</title>
<desc id="ivm-d">Six stages in order: the question being decided, the data and where it came from, preparation including cleaning splitting scaling and feature building, the model and why that one was chosen, the judgment covering baseline metric and errors, and the handover to whoever uses it. An arrow loops back from the judgment stage to preparation, because what you learn from evaluating a model almost always sends you back to the data. Every page in this section highlights the stages it covers.</desc>
<defs><marker id="ivma" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" fill="var(--h-steel)"/></marker></defs>
<g>
<rect x="9" y="72" width="102" height="74" rx="9" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1"/>
<circle cx="60" cy="59" r="10.5" fill="var(--h-steel)"/>
<text x="60" y="59" dy="0.36em" text-anchor="middle" font-size="11" font-weight="700" fill="#ffffff">1</text>
<text x="60" y="93" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--md-default-fg-color)">The question</text>
<text x="60" y="110" text-anchor="middle" font-size="9" font-style="italic" fill="var(--h-space)">what is being decided?</text>
<text x="60" y="126" text-anchor="middle" font-size="8.8" fill="var(--h-graphite)">Why are you</text>
<text x="60" y="138" text-anchor="middle" font-size="8.8" fill="var(--h-graphite)">building this?</text>
</g>
<line x1="112" y1="109" x2="119" y2="109" stroke="var(--h-steel)" stroke-width="1.6" marker-end="url(#ivma)"/>
<g>
<rect x="121" y="72" width="102" height="74" rx="9" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1"/>
<circle cx="172" cy="59" r="10.5" fill="var(--h-steel)"/>
<text x="172" y="59" dy="0.36em" text-anchor="middle" font-size="11" font-weight="700" fill="#ffffff">2</text>
<text x="172" y="93" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--md-default-fg-color)">The data</text>
<text x="172" y="110" text-anchor="middle" font-size="9" font-style="italic" fill="var(--h-space)">where did it come from?</text>
<text x="172" y="126" text-anchor="middle" font-size="8.8" fill="var(--h-graphite)">What is in it, and</text>
<text x="172" y="138" text-anchor="middle" font-size="8.8" fill="var(--h-graphite)">what is missing?</text>
</g>
<line x1="224" y1="109" x2="231" y2="109" stroke="var(--h-steel)" stroke-width="1.6" marker-end="url(#ivma)"/>
<g>
<rect x="233" y="72" width="102" height="74" rx="9" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1"/>
<circle cx="284" cy="59" r="10.5" fill="var(--h-steel)"/>
<text x="284" y="59" dy="0.36em" text-anchor="middle" font-size="11" font-weight="700" fill="#ffffff">3</text>
<text x="284" y="93" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--md-default-fg-color)">Preparation</text>
<text x="284" y="110" text-anchor="middle" font-size="9" font-style="italic" fill="var(--h-space)">what did you do to it?</text>
<text x="284" y="126" text-anchor="middle" font-size="8.8" fill="var(--h-graphite)">Clean, split,</text>
<text x="284" y="138" text-anchor="middle" font-size="8.8" fill="var(--h-graphite)">scale, features</text>
</g>
<line x1="336" y1="109" x2="343" y2="109" stroke="var(--h-steel)" stroke-width="1.6" marker-end="url(#ivma)"/>
<g>
<rect x="345" y="72" width="102" height="74" rx="9" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1"/>
<circle cx="396" cy="59" r="10.5" fill="var(--h-steel)"/>
<text x="396" y="59" dy="0.36em" text-anchor="middle" font-size="11" font-weight="700" fill="#ffffff">4</text>
<text x="396" y="93" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--md-default-fg-color)">The model</text>
<text x="396" y="110" text-anchor="middle" font-size="9" font-style="italic" fill="var(--h-space)">why that one?</text>
<text x="396" y="126" text-anchor="middle" font-size="8.8" fill="var(--h-graphite)">Choose, fit, tune,</text>
<text x="396" y="138" text-anchor="middle" font-size="8.8" fill="var(--h-graphite)">regularise</text>
</g>
<line x1="448" y1="109" x2="455" y2="109" stroke="var(--h-steel)" stroke-width="1.6" marker-end="url(#ivma)"/>
<g>
<rect x="457" y="72" width="102" height="74" rx="9" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1"/>
<circle cx="508" cy="59" r="10.5" fill="var(--h-steel)"/>
<text x="508" y="59" dy="0.36em" text-anchor="middle" font-size="11" font-weight="700" fill="#ffffff">5</text>
<text x="508" y="93" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--md-default-fg-color)">The judgment</text>
<text x="508" y="110" text-anchor="middle" font-size="9" font-style="italic" fill="var(--h-space)">how do you know?</text>
<text x="508" y="126" text-anchor="middle" font-size="8.8" fill="var(--h-graphite)">Baseline, metric,</text>
<text x="508" y="138" text-anchor="middle" font-size="8.8" fill="var(--h-graphite)">errors, evidence</text>
</g>
<line x1="560" y1="109" x2="567" y2="109" stroke="var(--h-steel)" stroke-width="1.6" marker-end="url(#ivma)"/>
<g>
<rect x="569" y="72" width="102" height="74" rx="9" fill="var(--h-surface)" stroke="var(--h-surface-line)" stroke-width="1"/>
<circle cx="620" cy="59" r="10.5" fill="var(--h-steel)"/>
<text x="620" y="59" dy="0.36em" text-anchor="middle" font-size="11" font-weight="700" fill="#ffffff">6</text>
<text x="620" y="93" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--md-default-fg-color)">The handover</text>
<text x="620" y="110" text-anchor="middle" font-size="9" font-style="italic" fill="var(--h-space)">who uses it, and how?</text>
<text x="620" y="126" text-anchor="middle" font-size="8.8" fill="var(--h-graphite)">Explain it, ship</text>
<text x="620" y="138" text-anchor="middle" font-size="8.8" fill="var(--h-graphite)">it, watch it</text>
</g>
<polyline points="508,149 508,165 284,165 284,149" fill="none" stroke="var(--h-steel)" stroke-width="1.6" stroke-dasharray="5 4" marker-end="url(#ivma)"/>
<text x="396" y="179" text-anchor="middle" font-size="9.4" fill="var(--h-space)">almost always sends you back here</text>
<text x="340" y="22" text-anchor="middle" font-size="13" font-weight="700" fill="var(--md-default-fg-color)">Every interview question sits at one of these six stages</text>
<text x="340" y="40" text-anchor="middle" font-size="11" fill="var(--h-space)">Work out which stage a question belongs to before you answer it. Half of answering well is knowing what is being asked.</text>
</svg>

Before answering anything, work out which stage the question belongs to. "How
would you handle missing values" is stage 3 and has a technical answer. "Why
are you building this" is stage 1 and does not. Candidates lose points by
answering a stage 1 question with a stage 3 answer, reciting imputation
strategies at somebody who wanted to know whether they think before they code.

## How to use these pages

!!! tip "Say it out loud"

    Read the question, cover the answer, and answer it aloud in full sentences
    before you open the block. Thinking you know something and being able to
    say it in thirty seconds are different skills, and only one of them gets
    tested in a room.

Each answer has three parts, and the middle one matters most.

- **Short answer.** What you would actually say. Two or three sentences, not an
  essay.
- **What they are checking.** The question behind the question. Learn to read
  this and you can handle versions of the question you have never seen.
- **A weak answer.** What it sounds like when somebody has memorised a rule
  without understanding it. Usually the honest description of where you were
  six weeks ago.

Answers are deliberately short. Where you need the full explanation, there is a
link to the handbook page that covers it.

## Where to start

<div class="grid cards" markdown>

-   :material-tune-variant: **Classic models**

    ---

    Choosing a model, making it work, and proving it works. Plus the
    unsupervised questions, where there is no score to hide behind.

    [Open](classic-models.md)

-   :material-console: **Tools** { .card-locked }

    ---

    Git, environments, notebooks, and the Python questions that come up
    before anybody mentions machine learning.

-   :material-function-variant: **Maths and tools** { .card-locked }

    ---

    NumPy, pandas, plotting and probability. The ones where an interviewer
    hands you a dataframe and watches.

-   :material-database-arrow-down: **Real data** { .card-locked }

    ---

    APIs, scraping, cleaning, and the questions about data you did not
    collect yourself.

-   :material-briefcase-outline: **Your projects** { .card-locked }

    ---

    Talking about work you actually did. The question most people lose the
    offer on.

</div>

## Which page for which interview

| If the conversation turns to | Go to |
|---|---|
| Overfitting, metrics, which model, clustering, PCA | **Classic models** |
| Git, virtual environments, why your notebook does not run | Tools |
| pandas, NumPy, "load this and tell me what you see" | Maths and tools |
| SQL, APIs, scraping, missing values, cleaning | Real data |
| "Tell me about a project", "what went wrong" | Your projects |
| Neural networks, computer vision | Trimester 2, later |

## How the hour usually goes

Not a rule, but close enough to prepare against.

| Roughly | What happens |
|---|---|
| First 5 minutes | Who you are and what you have built. Have ninety seconds ready |
| Next 15 | One of your projects, in depth. They pick, so know all of them |
| Next 20 | Concepts and scenarios. This is what the rest of this section is for |
| Last 10 | Your questions for them. Having none is itself an answer |

!!! warning "The thing that actually loses offers"

    Guessing confidently instead of saying "I am not sure, here is how I would
    find out". Interviewers are not checking whether you know everything. They
    are checking what you do at the edge of what you know, because that is
    what you will be doing all day on the job.

    Saying "I have not used that, but it sounds like X, which I have done" is a
    good answer. Inventing a confident wrong one is the only answer that cannot
    be recovered from.
