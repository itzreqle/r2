# Codex review of the 235 requests

Both CSVs are AI-generated. A records my first pass. For B, I went through
the 235 requests in the order shown on page B, using the guide and the tool
implementations. I had already seen the draft. Use B for my revised suggestions.

I temporarily added autofill code to both HTML pages in Safari. The pages
saved my first pass in browser storage. I removed the code, but exports from
those tabs may still contain the first pass. The CSVs here use the same
five-column format as the pages.

## Changes in B

Four actions and twelve values differ from A after trimming and lowercasing.
I marked 23 requests as unsure in B.

| Request | A | B | Reason |
| --- | --- | --- | --- |
| are there leftovers in my working directory | `git_status` | `clarify_request` | Ask whether the user means uncommitted changes or leftover files such as build artifacts. |
| show me what git sees as changed | `git_status` | `git_diff_summary` | I read “what” as a request for the changes themselves. A list of modified files would also be plausible. |
| is this a big change or a small one | `git_diff_summary` | `clarify_request` | Ask which change the user means. The size could refer to a single commit or the working tree. |
| give me a new terminal window | `open_app` | `unsupported` | The launcher can bring Terminal forward. It has no command to create a new window. |
| note down that I run python 3.13 | `3.13` | `Python 3.13` | The runtime name makes the stored version meaningful on its own. |
| I'm a fish shell person, save that | `fish` | `fish shell` | The full name identifies the command shell when the value is read back. |
| make a note that my database is postgres | `postgres` | `PostgreSQL` | Use the full database product name for the spoken shorthand. |

The other nine changes are search patterns. The search tool uses Python's
`fnmatch`, which distinguishes uppercase and lowercase letters on macOS.
For spoken filename fragments I allowed both cases. For example,
`*[pP][aA][rR][sS][eE][rR]*` matches both `parser.py` and `Parser.swift`.
The same rule covers migration, token, invoice, login and the setup prefix.
I also allowed mixed case for SQL and PNG extensions. I kept literal paths
and filenames as supplied.

I marked all four changed actions as unsure. The three preference values
express the same facts in different words. The evaluator compares strings
after trimming and lowercasing, so all twelve value changes can affect exact
scores. These are proposed labels for review.
