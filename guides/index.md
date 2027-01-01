# Writing a guide

Each other `.md` file of this folder is one guide at `/guides/NAME`, where NAME is its file name without `.md`.
Adding the file is all that a new guide needs: the list at `/guides`, the pages of its models and GPUs, the sitemap
and the feed at `/guides/rss.xml` find it by themselves. This file is not a guide.

A guide starts with its front matter:

```yaml
---
title: "Run a model locally"
description: "One or two sentences for the list, search engines and link previews."
date: 2027-01-01
updated: 2027-01-01
author: Your Name
authorUrl: https://github.com/you
tags: ai inference gpu
models: qwen4-35b-a3b
gpus: nvidia-geforce-rtx-5090 nvidia-geforce-rtx-4090
cover: https://example.com/cover.webp
---
```

- `models` and `gpus` are keys of the catalogue, separated by spaces: the last part of `/models/KEY` and `/gpus/KEY`.
  A key that the catalogue does not know fails the tests. `cover` is optional.
- A value with `: ` or ` #` in it, or one that starts with a sign such as `[` or `-`, is written as a JSON string in quotes.
- The first `# Heading` is the title on the page and is not repeated; `##` and `###` headings make the contents list.
- Links to pages of this site start with `/` (`/models/qwen4-35b-a3b`, `/runs/ID`).
- A picture is `![What it shows](https://...)`. A clip with its poster is a block:

```markdown
:::video{src="https://example.com/clip.mp4" poster="https://example.com/clip.webp"}
What the clip shows.
:::
```

  A clip never plays by itself; it starts muted when the reader presses play.
