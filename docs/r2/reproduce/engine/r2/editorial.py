"""Greek editorial normalization for the second Kairos revision.

Public API: clean_text(text, context='', gloss=False, verbatim=False),
clean_paper(data), clean_atlas(data), clean_source_links(text), glossary_note().

Insert glossary_note() ONCE in the existing opening atlas material, before the
body. All other cleaning uses gloss=False; public bibliography titles, formula
strings (tex/display), machine identifiers, section order and numbering remain
unchanged. Both document cleaners return independent copies and are idempotent.
SRC is verbatim: only private source hyperlinks may be removed there.
"""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

SOURCE_TITLES = {
    'S1': 'Καιρός.md, 29/11/2026',
    'S2': 'Καιρός πρωτότυπο r2.md, 29/11/2026',
    'S3': 'Brief για τον Στυλιανό - Καιρός.md, 29/11/2026',
}
SOURCE_FILE_IDS = {
    '601c478b69548191bec08dac2881e095': 'S1',
    '607d60e7080c8191812640c8fdf714fb': 'S2',
    '949b8c213fd08191bc32bc410acee549': 'S3',
}
PRIVATE_URL_RE = re.compile(
    r'(?:https?://(?:www\.)?chatgpt\.com/library[^\s<>"\)\]]*'
    r'|(?:oai-library|library-file|mcp-resource)://[^\s<>"\)\]]*)', re.I)


def source_id_for(value: str) -> str | None:
    """Identify only the three actual internal source documents."""
    for fragment, source_id in SOURCE_FILE_IDS.items():
        if fragment in value:
            return source_id
    if re.search(r'Brief για τον Στυλιανό', value, re.I):
        return 'S3'
    if re.search(r'Καιρός\s*:?[ ]*πρωτότυπο', value, re.I):
        return 'S2'
    if re.search(r'Καιρός\.md', value, re.I):
        return 'S1'
    return None


def source_citation(source_id: str) -> str:
    return f'[{source_id}] {SOURCE_TITLES[source_id]}'


def clean_source_links(text: str) -> str:
    """Replace private links, including links embedded in prose, with citations.

    Known links retain the exact canonical filename/date. Unknown private links
    retain a human-readable label when present, rather than guessing a source.
    Public research URLs are untouched.
    """
    def markdown(match: re.Match) -> str:
        label, target = match.group(1), match.group(2)
        if not PRIVATE_URL_RE.search(target):
            return match.group(0)
        sid = source_id_for(target) or source_id_for(label)
        return source_citation(sid) if sid else label
    text = re.sub(r'\[([^\]]*)\]\(([^\)]+)\)', markdown, text)
    def html_link(match: re.Match) -> str:
        target, label = match.group(2), match.group(3)
        if not PRIVATE_URL_RE.search(target):
            return match.group(0)
        sid = source_id_for(target) or source_id_for(label)
        return source_citation(sid) if sid else label
    text = re.sub(r'<(?:a|link)\b[^>]*?href=([\'\"])(.*?)\1[^>]*>(.*?)</(?:a|link)>',
                  html_link, text, flags=re.I | re.S)
    return PRIVATE_URL_RE.sub(
        lambda m: source_citation(sid) if (sid := source_id_for(m.group(0)))
        else 'εσωτερική πηγή', text)


def glossary_note() -> str:
    """The volume's sole English parenthetical terminology introduction."""
    return (
        'Ορολογία του τόμου: διανύσματα ενσωμάτωσης (embeddings)· '
        'λεκτικές μονάδες (tokens) όταν αντιστοιχούν σε λέξεις ή τμήματα λέξεων· '
        'γενικότερα, συμβολικές μονάδες, και ειδικότερα ακουστικές, '
        'φωνητικές, μουσικές ή σημασιολογικές μονάδες, ανάλογα με το περιεχόμενό τους· '
        'τεμαχισμός σε λεκτικές μονάδες (tokenization) για κείμενο· '
        'κωδικοποίηση θέσης (positional encoding)· στοίβα (stack)· '
        'υπολειμματική σύνδεση (residual)· προσαρμογέας (adapter)· '
        'δέσμευση (commit)· προγενέστερη τεχνική (prior art). '
        'Ο γενικός όρος «συμβολικές μονάδες» δεν προϋποθέτει λεκτικό περιεχόμενο. '
        'Για την περιοδική επεξεργασία και ενσωμάτωση της εμπειρίας '
        'χρησιμοποιείται ο όρος «κύκλος ενσωμάτωσης».'
    )


def _capitalized_like(source: str, replacement: str) -> str:
    if source and source[0].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


def _sub(pattern: str, replacement: str, text: str, flags: int = re.I) -> str:
    return re.sub(pattern, lambda m: _capitalized_like(m.group(0), replacement), text, flags=flags)


def _clean_prose(text: str, context: str) -> str:
    # Actual corpus corrections precede terminology rules to preserve syntax.
    fixes = {
        'οι λεκτικές σύμβολα': 'οι λεκτικές μονάδες σύμβολα του λεξιλογίου',
        'είναι δική μου συμπλήρωση': 'είναι συμπλήρωση του τόμου',
        'Προτιμώ περάτωση': 'Προτιμάται η περάτωση',
        'Ερμηνεύω πρώτα την πίεση': 'Η πίεση ερμηνεύεται αρχικά',
        'Προτιμώ Α:': 'Προτιμάται η Α:',
        'Προτείνω ίδια μικρή βάση και δεδομένα, προσθήκη ενός μηχανισμού κάθε φορά και επιλεγμένα ζεύγη για αλληλεπιδράσεις.':
            'Προτείνεται σύγκριση με την ίδια μικρή βάση και τα ίδια δεδομένα, με προσθήκη ενός μηχανισμού κάθε φορά και επιλεγμένων ζευγών για τις αλληλεπιδράσεις.',
        'Δεν υποστηρίζεται ότι αναπαράγει ανθρώπινο ύπνο ή ότι ένας κύκλος είκοσι τεσσάρων ωρών είναι καθολικά βέλτιστος.':
            'Δεν υποστηρίζεται βιολογική αντιστοιχία του κύκλου ενσωμάτωσης ούτε καθολική βέλτιστη διάρκεια είκοσι τεσσάρων ωρών.',
    }
    for old, new in fixes.items():
        text = text.replace(old, new)

    # Prevent repeated bilingual explanations; the opening note supplies them.
    text = re.sub(r'\s*\((?:embeddings?|tokens?|tokenization|positional encoding|stack|residual|adapters?|commit|prior art)\)', '', text, flags=re.I)

    # Embeddings: genitives and compound names are resolved before simple nouns.
    text = _sub(r'επιλογή token embedding', 'επιλογή διανύσματος ενσωμάτωσης λεκτικής μονάδας', text)
    text = _sub(r'\btoken embeddings\b', 'διανύσματα ενσωμάτωσης λεκτικών μονάδων' if context in {'C00', 'T00', 'F00'} else 'διανύσματα ενσωμάτωσης συμβολικών μονάδων', text)
    text = _sub(r'\btoken embedding\b', 'διάνυσμα ενσωμάτωσης λεκτικής μονάδας' if context in {'C00', 'T00', 'F00'} else 'διάνυσμα ενσωμάτωσης συμβολικής μονάδας', text)
    text = _sub(r'των embeddings\b', 'των διανυσμάτων ενσωμάτωσης', text)
    text = _sub(r'ορθογωνιότητα embeddings\b', 'ορθογωνιότητα διανυσμάτων ενσωμάτωσης', text)
    text = _sub(r'του embedding\b', 'του διανύσματος ενσωμάτωσης', text)
    text = _sub(r'\bembeddings\b', 'διανύσματα ενσωμάτωσης', text)
    text = _sub(r'\bembedding\b', 'διάνυσμα ενσωμάτωσης', text)

    # Token vocabulary is modality-sensitive, not a universal lexical synonym.
    lexical = context in {'C00', 'T00', 'F00', 'S01'}
    kind = 'λεκτικ' if lexical else 'συμβολικ'
    for adjective, greek in [('acoustic', 'ακουστικ'), ('audio', 'ακουστικ'),
                             ('phonetic', 'φωνητικ'), ('music', 'μουσικ'),
                             ('musical', 'μουσικ'), ('semantic', 'σημασιολογικ'),
                             ('lexical', 'λεκτικ'), ('text', 'λεκτικ')]:
        text = _sub(rf'\b{adjective} tokens\b', greek + 'ές μονάδες', text)
        text = _sub(rf'\b{adjective} token\b', greek + 'ή μονάδα', text)
    for stem in ('ακουστικ', 'φωνητικ', 'μουσικ', 'σημασιολογικ', 'λεκτικ', 'συμβολικ'):
        text = _sub(rf'{stem}ά tokens\b', stem + 'ές μονάδες', text)
        text = _sub(rf'{stem}ό token\b', stem + 'ή μονάδα', text)
        text = _sub(rf'{stem}ών tokens\b', stem + 'ών μονάδων', text)
    text = _sub(r'η tokenization\b', 'ο τεμαχισμός σε λεκτικές μονάδες' if lexical else 'ο τεμαχισμός σε συμβολικές μονάδες', text)
    text = _sub(r'\btokenization\b', 'τεμαχισμός σε λεκτικές μονάδες' if lexical else 'τεμαχισμός σε συμβολικές μονάδες', text)
    text = _sub(r'\btokenizers?\b', 'μηχανισμός τεμαχισμού σε λεκτικές μονάδες', text)
    text = _sub(r'ίσα tokens\b', f'ίδιες {kind}ές μονάδες', text)
    text = _sub(r'πολλά tokens\b', f'πολλές {kind}ές μονάδες', text)
    text = _sub(r'μελλοντικά tokens\b', f'μελλοντικές {kind}ές μονάδες', text)
    text = _sub(r'των tokens\b', f'των {kind}ών μονάδων', text)
    text = _sub(r'του token\b', f'της {kind}ής μονάδας', text)
    text = _sub(r'δείκτης token\b', f'δείκτης {kind}ής μονάδας', text)
    text = _sub(r'θέση token\b', f'θέση {kind}ής μονάδας', text)
    text = _sub(r'/token\b', f'/{kind}ής μονάδας', text)
    text = _sub(r'\btokens\b', f'{kind}ές μονάδες', text)
    text = _sub(r'\btoken\b', f'{kind}ή μονάδα', text)

    text = _sub(r'\bpositional encodings\b', 'κωδικοποιήσεις θέσης', text)
    text = _sub(r'\bpositional encoding\b', 'κωδικοποίηση θέσης', text)
    text = _sub(r'του stack\b', 'της στοίβας', text)
    text = _sub(r'στο stack\b', 'στη στοίβα', text)
    text = _sub(r'το stack\b', 'η στοίβα', text)
    text = _sub(r'\bstacks\b', 'στοίβες', text)
    text = _sub(r'\bstack\b', 'στοίβα', text)

    # Residual is a connection or a branch's added signal, not a zero identity.
    text = _sub(r'μηδενικό residual\b', 'μηδενική πρόσθετη έξοδος στην υπολειμματική σύνδεση', text)
    text = _sub(r'η residual-only εκδοχή', 'η εκδοχή μόνο με υπολειμματική σύνδεση', text)
    text = _sub(r'\bresidual-only\b', 'μόνο υπολειμματική σύνδεση', text)
    text = _sub(r'το residual σήμα', 'το σήμα της υπολειμματικής σύνδεσης', text)
    text = _sub(r'\bresidual μεταβολές χαμηλού βαθμού', 'μεταβολές χαμηλού βαθμού μέσω υπολειμματικής σύνδεσης', text)
    text = _sub(r'\bresidual μεταβολές', 'μεταβολές μέσω υπολειμματικής σύνδεσης', text)
    text = _sub(r'\bresidual υπομονάδες', 'υπομονάδες με υπολειμματική σύνδεση', text)
    text = _sub(r'\bresidual συνδέσεις', 'υπολειμματικές συνδέσεις', text)
    text = _sub(r'στο residual\b', 'στην υπολειμματική σύνδεση', text)
    text = _sub(r'του residual\b', 'της υπολειμματικής σύνδεσης', text)
    text = _sub(r'το residual\b', 'η υπολειμματική σύνδεση', text)
    text = _sub(r'\bresidual\b', 'υπολειμματική σύνδεση', text)

    text = _sub(r'των adapters\b', 'των προσαρμογέων', text)
    text = _sub(r'του adapter\b', 'του προσαρμογέα', text)
    text = _sub(r'υποψήφιος adapter\b', 'υποψήφιος προσαρμογέας', text)
    text = _sub(r'ένας adapter\b', 'ένας προσαρμογέας', text)
    text = _sub(r'ο adapter\b', 'ο προσαρμογέας', text)
    text = _sub(r'κοινό adapter\b', 'κοινό προσαρμογέα', text)
    text = _sub(r'σε adapter\b', 'σε προσαρμογέα', text)
    text = _sub(r'και adapter\b', 'και προσαρμογέα', text)
    text = _sub(r'έναν adapter\b', 'έναν προσαρμογέα', text)
    text = _sub(r'τον adapter\b', 'τον προσαρμογέα', text)
    text = _sub(r'\badapters\b', 'προσαρμογείς', text)
    text = _sub(r'\badapter\b', 'προσαρμογέας', text)
    text = _sub(r'μη διπλού commit\b', 'μη διπλής δέσμευσης', text)
    text = _sub(r'εγγυήσεις commit\b', 'εγγυήσεις δέσμευσης', text)
    text = _sub(r'του commit\b', 'της δέσμευσης', text)
    text = _sub(r'\bcommitted\b', 'δεσμευμένων', text)
    text = _sub(r'\bcommits\b', 'δεσμεύσεις', text)
    text = _sub(r'\bcommit\b', 'δέσμευση', text)
    text = _sub(r'\bprior[ -]art\b', 'προγενέστερη τεχνική', text)
    for old, new in [('ύπνους', 'κύκλους ενσωμάτωσης'), ('ύπνων', 'κύκλων ενσωμάτωσης'),
                     ('ύπνου', 'κύκλου ενσωμάτωσης'), ('ύπνοι', 'κύκλοι ενσωμάτωσης'),
                     ('ύπνος', 'κύκλος ενσωμάτωσης'), ('ύπνο', 'κύκλο ενσωμάτωσης')]:
        text = _sub(rf'\b{old}\b', new, text)
    text = _sub(r'\bsleep\b', 'κύκλος ενσωμάτωσης', text)
    # Case repairs after compound nominal substitutions in the actual corpus.
    text = _sub(r'ίδια τεμαχισμός σε', 'ίδιο τεμαχισμό σε', text)
    text = _sub(r'seeds, τεμαχισμός σε λεκτικές μονάδες', 'seeds, τεμαχισμό σε λεκτικές μονάδες', text)
    text = _sub(r'τον ίδιο μηχανισμός τεμαχισμού', 'τον ίδιο μηχανισμό τεμαχισμού', text)
    text = _sub(r'ίδιο μηχανισμός τεμαχισμού', 'ίδιο μηχανισμό τεμαχισμού', text)
    return text


def clean_text(text: str, context: str = '', gloss: bool = False, verbatim: bool = False) -> str:
    """Clean visible prose while preserving code, math, tags and public URLs.

    context is a paper ID (C00/T00/F00/S01 provide a lexical default); explicit
    acoustic/phonetic/music/semantic adjectives override that default. The
    corpus uses an opening glossary, so gloss=False is the standard. gloss=True
    prepends that one note for callers composing a standalone document.
    """
    text = clean_source_links(text)
    if verbatim:
        return text
    # Formal names cited in prose/labels follow the same Greek vocabulary as
    # displayed mathematics. This changes labels only, not quantities or IDs.
    # Keep executable fenced blocks and public URLs outside this prose pass.
    def localize_names(part: str) -> str:
        part = part.replace('tcommit(b)≤tquery(a)', 'χρόνος δέσμευσης(b)≤χρόνος ερωτήματος(a)')
        part = re.sub(r'\bcommit(?=\s*\()', 'δέσμευση', part)
        part = re.sub(r'\btokens(?=\s*\()', 'μονάδες', part)
        part = re.sub(r'\bstack(?=\s*(?:\(|_))', 'στοίβα', part)
        part = re.sub(r'\bP_adapter\b', 'P_προσαρμ.', part)
        return part
    parts = re.split(r'(```[\s\S]*?```|https?://[^\s<>\)\]]+)', text)
    text = ''.join(part if index % 2 else localize_names(part) for index, part in enumerate(parts))
    protected: list[str] = []
    def hold(match: re.Match) -> str:
        protected.append(match.group(0))
        return f'\ue000{len(protected)-1}\ue001'
    # Formula function names and underscored identifiers are semantic symbols.
    pattern = (r'```[\s\S]*?```|`[^`]*`|\$\$[\s\S]*?\$\$|\$[^$\n]*\$'
               r'|\\\([\s\S]*?\\\)|\\\[[\s\S]*?\\\]'
               r'|<[^>]+>|https?://[^\s<>\)\]]+'
               r'|\b(?:commit|token|embedding|adapter|residual)(?=\s*\()'
               r'|\b[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+\b')
    text = re.sub(pattern, hold, text)
    text = _clean_prose(text, context)
    text = re.sub(r'\ue000(\d+)\ue001', lambda m: protected[int(m.group(1))], text)
    return (glossary_note() + '\n\n' + text) if gloss else text


STRUCTURAL_KEYS = {'id', 'from', 'to', 'type', 'kind', 'color', 'fill', 'stroke',
                   'shape', 'style', 'tex', 'display', 'figure_ids', 'used_by',
                   'hard_dependencies', 'optional_dependencies', 'paper_ids',
                   'path', 'file', 'filename', 'pdf', 'image', 'source_id'}


def _rewrite_citations(text: str, mapping: dict[str, str]) -> str:
    def repl(match: re.Match) -> str:
        body = match.group(1)
        # Single references and lists; preserve punctuation and separators.
        return '[' + re.sub(r'(?<!\w)(?:' + '|'.join(map(re.escape, mapping)) + r')(?!\w)',
                            lambda m: mapping[m.group(0)], body) + ']'
    if not mapping:
        return text
    return re.sub(r'\[([^\]\n]+)\]', repl, text)


def _clean_reference(ref: dict, context: str) -> tuple[dict, tuple[str, str] | None]:
    result = copy.deepcopy(ref)
    old_id = str(ref.get('id', ''))
    title, url = str(ref.get('title', '')), str(ref.get('url', ''))
    # K17's inherited URL points at the wrong document; keep its atlas identity.
    if old_id == 'K17':
        return {'id': 'K17', 'title': 'ATLAS.pdf, 30/11/2026'}, None
    elif re.fullmatch(r'(?:P\d{2}|F00|C00|S0[123]|T00|V00)', old_id) and not re.match(r'https?://', url):
        return {'id': old_id, 'title': f'{old_id}.pdf, 30/11/2026'}, None
    elif old_id == 'G' and (not re.match(r'https?://', url) or 'graph.json' in title):
        return {'id': 'G', 'title': 'graph.json, 29/11/2026'}, None
    else:
        sid = source_id_for(url) or source_id_for(title)
        if sid:
            mapping = (old_id, sid) if old_id and old_id != sid else None
            return {'id': sid, 'title': SOURCE_TITLES[sid]}, mapping
        else:
            # Public scholarly titles retain their published spelling/language.
            if PRIVATE_URL_RE.search(url):
                result['url'] = ''
            result['title'] = clean_source_links(title)
            mapping = None
    for key in ('note', 'description'):
        if isinstance(result.get(key), str):
            result[key] = clean_text(result[key], context=context)
    return result, mapping


def _clean_document(data: dict, context: str) -> dict:
    result = copy.deepcopy(data)
    mapping: dict[str, str] = {}
    refs = []
    for ref in result.get('references', []):
        if isinstance(ref, dict):
            clean, remap = _clean_reference(ref, context)
            refs.append(clean)
            if remap:
                mapping[remap[0]] = remap[1]
        else:
            refs.append(clean_text(str(ref), context=context))
    def visit(value: Any, key: str = '') -> Any:
        if key in STRUCTURAL_KEYS:
            return copy.deepcopy(value)
        if isinstance(value, str):
            if key == 'url':
                return '' if PRIVATE_URL_RE.search(value) else value
            return clean_text(_rewrite_citations(value, mapping), context=context)
        if isinstance(value, list):
            return [visit(item) for item in value]
        if isinstance(value, dict):
            return {k: visit(v, k) for k, v in value.items() if k != 'references'}
        return value
    result = visit(result)
    if 'references' in data:
        # Reference notes can themselves cite renamed local source IDs.
        for ref in refs:
            if isinstance(ref, dict):
                for k in ('note', 'description'):
                    if isinstance(ref.get(k), str):
                        ref[k] = _rewrite_citations(ref[k], mapping)
        result['references'] = refs
    # The bibliography gives filenames only. Retain K17's useful locator in the
    # introduction, rather than attaching explanatory prose to the source entry.
    if context == 'P08' and any(isinstance(r, dict) and r.get('id') == 'K17' for r in refs):
        body = json.dumps(result.get('sections', []), ensure_ascii=False)
        if 'διάγραμμα 17' not in body:
            for section in result.get('sections', []):
                if re.match(r'^1[.\s]', section.get('title', '')) and section.get('paragraphs'):
                    section['paragraphs'][0] += ' Η σχηματική αναφορά είναι το διάγραμμα 17 του άτλαντα [K17].'
                    break
    return result


def clean_paper(data: dict) -> dict:
    """Normalize all visible fields of a paper, retaining content/order/IDs."""
    if data.get('id') == 'SRC':
        def only_links(value: Any) -> Any:
            if isinstance(value, str): return clean_source_links(value)
            if isinstance(value, list): return [only_links(v) for v in value]
            if isinstance(value, dict): return {k: only_links(v) for k, v in value.items()}
            return value
        return only_links(data)
    return _clean_document(data, str(data.get('id', '')))


def clean_atlas(data: dict) -> dict:
    """Clean atlas prose/labels, remapping old Brief [S2] to global [S3].

    Diagram node/edge IDs and formula tex/display are unchanged. Add the opening
    glossary note separately, after this function, to keep English glosses once.
    """
    return _clean_document(data, 'ATLAS')


def _walk_strings(value: Any, path: str = ''):
    if isinstance(value, dict):
        for k, v in value.items(): yield from _walk_strings(v, path + '/' + k)
    elif isinstance(value, list):
        for i, v in enumerate(value): yield from _walk_strings(v, path + '/' + str(i))
    elif isinstance(value, str):
        yield path, value


def audit_corpus(root: str | Path) -> dict:
    """Read actual v2 paper JSON and atlas; test preservation and list leftovers."""
    root = Path(root)
    report = {'documents': [], 'errors': [], 'leftovers': [], 'strict_internal_entries': 0}
    paths = [root / 'atlas_content.json'] + sorted((root / 'v2/output/papers').glob('*.json'))
    target = re.compile(r'\b(?:embeddings?|tokens?|tokenization|tokenizer|positional encoding|stack|residual|adapters?|commit|prior[ -]art|ύπνος|ύπνου|ύπνο)\b', re.I)
    for path in paths:
        old = json.loads(path.read_text(encoding='utf-8'))
        new = clean_atlas(old) if path.name == 'atlas_content.json' else clean_paper(old)
        clean_again = clean_atlas(new) if path.name == 'atlas_content.json' else clean_paper(new)
        if new != clean_again: report['errors'].append(f'{path.name}: non-idempotent')
        for ref in new.get('references', []):
            if not isinstance(ref, dict): continue
            rid = ref.get('id', '')
            if rid in SOURCE_TITLES or re.fullmatch(r'(?:P\d{2}|F00|C00|S0[123]|T00|V00|G|K17)', rid):
                report['strict_internal_entries'] += 1
                if set(ref) != {'id', 'title'}:
                    report['errors'].append(f'{path.name}:{rid}: non-strict internal entry')
                if re.search(r'v2[/\\]|library|Αναγνώ', json.dumps(ref, ensure_ascii=False), re.I):
                    report['errors'].append(f'{path.name}:{rid}: stale internal citation')
        before, after = dict(_walk_strings(old)), dict(_walk_strings(new))
        for key, val in before.items():
            if key.endswith(('/tex', '/display')) and after.get(key) != val:
                report['errors'].append(f'{path.name}:{key}: altered equation')
        for key, val in after.items():
            if PRIVATE_URL_RE.search(val): report['errors'].append(f'{path.name}:{key}: private URL')
            if key.endswith(('/tex', '/display')) or '/references/' in key and key.endswith('/title'):
                continue
            if key.split('/')[-1] in STRUCTURAL_KEYS: continue
            for m in target.finditer(val):
                if m.end() < len(val) and val[m.end()] == '(': continue
                report['leftovers'].append({'document': path.name, 'field': key, 'term': m.group(0)})
        report['documents'].append({'name': path.name, 'changed_fields': sum(before.get(k) != v for k, v in after.items()),
                                    'equations_preserved': not any(x.startswith(path.name) and 'equation' in x for x in report['errors'])})
    return report


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument('--audit-output')
    args = parser.parse_args()
    audit = audit_corpus(args.root)
    if args.audit_output:
        Path(args.audit_output).write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(audit, ensure_ascii=True, indent=2))
    raise SystemExit(bool(audit['errors']))
