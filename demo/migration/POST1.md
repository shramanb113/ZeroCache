# Post 1 drafts (do not publish yet)

Numbers corrected 2026-12-01: an independent check found the scanner had missed one repo that uses halfvec (variable dimension). It is 1 of 35, not 0. Still blocked on a hand-labelled accuracy check of about 10 repos; put that number in the caveat line. Name no repo, and edit any line that isn't true to you.

## LinkedIn

Only 1 out of 35.

I looked at 35 open source AI projects that keep their embeddings in Postgres, and only one of them uses halfvec. That's the type that lets you index the bigger models.

Why does that bite later? The normal vector type stops at 2,000 dimensions for an index, while OpenAI's text-embedding-3-large gives you 3,072. So the day you switch models, the index fails. You only find out after you've paid to re-embed everything.

Everyone plans for their first embedding model. Almost nobody plans for the day it gets retired.

A few more things I found:
- 33 of 35 use the plain vector type
- 19 of 35 have a search function built for one exact vector size
- 20 of 35 mention more than one model

So a model switch is really a small migration. It touches the table, the index, the search function and the app code, all at the same time, and one miss means broken search.

Fair warning: it's a rough scan, mostly side projects, and my tool can be wrong.

I'm building ZeroCache to make that switch boring. Link in the comments.

If you've swapped embedding models in production, what broke first?

## X single post (best for reach)

I scanned 35 open source AI apps that store embeddings in Postgres.

Only one uses halfvec.

Switch to a bigger embedding model and your index breaks, and you only find out after you've already paid to re-embed every single document. Painful.

Everyone plans for their first model. Nobody plans for the day it gets retired.

(Rough scan, mostly side projects, and my tool can be wrong. I'm building ZeroCache so the switch is boring. Link in the reply.)

## X thread (longer version)

1/ I scanned 35 open source apps that use pgvector. Only one uses halfvec. Small thing, until the day you change embedding models.

2/ Here's why. The normal vector type can only be indexed up to 2,000 dimensions, and text-embedding-3-large gives you 3,072. So the index fails. You only learn that after you've already paid to re-embed everything. Ouch.

3/ Other things I saw. 33 of 35 use the plain vector type. 19 have a search function tied to one exact vector size. 20 mention more than one model. A model switch touches the table, the index, the search function and your app code, all at once, so it's never just one setting.

4/ Quick caveat. It's a rough scan, mostly side projects, and my tool can be wrong. I'm building ZeroCache so the switch is safer. It reads your repo first and never changes a thing. Link below.

## Playbook

- The first two lines carry the post. Put the number first.
- Post on a weekday morning in your audience's time zone, then stay online for the first hour.
- Answer every reply yourself with more than a thank you. X's published code weights replies far above likes, and LinkedIn says time spent reading counts.
- Put the repo link in the first comment on LinkedIn and in a reply on X.
- No pods, no tagging strangers, no asking for likes. It reads fake.
- No one can promise it goes viral. A clear number and an honest caveat are your best odds.
