"""Read-only evidence accesses the investigating arm can request.

Every observation is drawn from the recorded actions and screenshots. The action
view is the same stripped execution view the frozen prior reads, so neither arm
can see checker evidence, agent signals or annotation fields.
"""

from __future__ import annotations


class EvidenceTools:
    def __init__(self, album):
        self.album = album

    def inspect(self, index):
        album = self.album
        neighbours = [f"Action {j + 1}: {album.action_text(j)}"
                      for j in (index - 1, index + 1) if 0 <= j < len(album.actions)]
        return ([{"type": "text", "text": f"Inspected action {index + 1}: {album.action_text(index)}"}]
                + album.render_states(album.states_of(index))
                + [{"type": "text", "text": "Neighbouring actions\n" + "\n".join(neighbours)}])

    def compare(self, first, second):
        album = self.album
        content = []
        for index in (first, second):
            content.append({"type": "text", "text": f"Action {index + 1}: {album.action_text(index)}"})
            content.extend(album.render_states([('AFTER', album.post[index])]))
        return content

    def find(self, query):
        needle = query.casefold()
        matches = [i for i, action in enumerate(self.album.actions)
                   if needle in self.album.action_text(i).casefold()]
        lines = [f"Action {i + 1}: {self.album.action_text(i)}" for i in matches]
        return [{"type": "text", "text": f"FIND {query!r} matched {len(matches)} actions"
                 + ("\n" + "\n".join(lines) if lines else "")}]

    def execute(self, call):
        tool, arguments = call['tool'], call['arguments']
        if tool == 'INSPECT':
            return self.inspect(*arguments)
        if tool == 'COMPARE':
            return self.compare(*arguments)
        return self.find(*arguments)