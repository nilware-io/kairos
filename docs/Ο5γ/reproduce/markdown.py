"""Rebuild the editable Greek Markdown from an extracted Καιρός Ο5γ release.

Run: python reproduce/markdown.py
Optional: --root RELEASE --output DESTINATION

Default output is RELEASE/rebuilt/markdown. The SVGs are copied beside the
rebuilt text, so every relative figure link works. Source files are read only;
all Markdown outputs can be compared byte-for-byte with the packaged originals.
Uses only the Python standard library; no PDF renderer or network is required.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import html
import types
import shutil
import json
import re
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE.parent  # packaged as reproduce/markdown.py
PRIVATE = re.compile(r'https?://(?:www\.)?chatgpt\.com/library|(?:oai-library|library-file|mcp-resource)://', re.I)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def python_tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding='utf-8'), filename=str(path))


def literal_assignment(tree: ast.AST, name: str, function: str | None = None) -> Any:
    scope = tree
    if function is not None:
        scope = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == function)
    for node in ast.walk(scope):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(f'Assignment {function or "module"}.{name} not found')


def isolated_functions(tree: ast.Module, names: list[str], namespace: dict) -> dict:
    """Load only small text functions, avoiding PDF/graphics import side effects."""
    found = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in found} != set(names):
        raise ValueError(f'Missing text function: {names}')
    body = ast.Module(body=found, type_ignores=[])
    exec(compile(ast.fix_missing_locations(body), '<published-text-functions>', 'exec'), namespace)
    return namespace


def literal_argument(tree: ast.Module, function: str, prefix: str) -> str:
    scope = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == function)
    values = [n.value for n in ast.walk(scope) if isinstance(n, ast.Constant) and isinstance(n.value, str)
              and n.value.startswith(prefix)]
    if len(set(values)) != 1:
        raise ValueError(f'Expected unique rendering string {function}: {prefix!r}')
    return values[0]


def text_items(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [str(x) for x in value]
    return [str(value)]


def escape_label(value: str) -> str:
    return value.replace('\\', '\\\\').replace('[', '\\[').replace(']', '\\]')


class Edition:
    def __init__(self, root: Path, destination: Path, verify_published: bool = False):
        self.verify_published = verify_published
        self.root = root.resolve()
        self.destination = destination.resolve()
        self.engine = self.root / 'reproduce/engine'
        self.r2 = self.engine / 'r2'
        self.raw = self.root / 'papers'
        self.source_path = self.root / 'metadata/prototype-greek.md'
        protected = [self.root, self.root / 'papers', self.root / 'sources',
                     self.root / 'metadata', self.root / 'figures', self.root / 'reproduce']
        if self.destination == self.root or any(
            self.destination == p or p in self.destination.parents for p in protected[1:]):
            raise ValueError('Output must not overwrite any original release directory')
        self.inputs: set[Path] = set()
        self.figure_links: list[dict] = []
        self.equations: list[dict] = []
        self.inline_count = 0
        self.paper_stats: list[dict] = []
        self.outputs: list[Path] = []

        editorial_path = self.r2 / 'editorial.py'
        self.editor = types.ModuleType('editable_r2_editorial')
        self.editor.__file__ = str(editorial_path)
        exec(compile(editorial_path.read_text(encoding='utf-8'), str(editorial_path), 'exec'), self.editor.__dict__)
        self.inputs.add(editorial_path)

        math_path = self.root / 'reproduce/math_backend/math_r2.py'
        math_env = isolated_functions(python_tree(math_path), ['presentation_tex'], {})
        self.presentation_tex = math_env['presentation_tex']
        self.inputs.add(math_path)

        inline_path = self.r2 / 'inline_r2.py'
        inline_tree = python_tree(inline_path)
        inline_env = isolated_functions(inline_tree, ['spelling_table'],
                                        {'re': re, 'SPELLINGS': literal_assignment(inline_tree, 'SPELLINGS')})
        self.inline_table = inline_env['spelling_table']()
        self.inline_pattern = re.compile(r'(?<![\w])(?:' + '|'.join(
            re.escape(x) for x in sorted(self.inline_table, key=len, reverse=True)) + r')(?![\w])')
        self.inputs.add(inline_path)

        atlas_py = self.r2 / 'atlas_r2.py'
        self.atlas_tree = python_tree(atlas_py)
        atlas_env = isolated_functions(self.atlas_tree, ['clean', 'impersonal', 'human_transform'],
                                       {'EDITOR': self.editor})
        self.atlas_clean = atlas_env['clean']
        self.atlas_transform = atlas_env['human_transform']
        self.inputs.add(atlas_py)

        atlas_path = self.root / 'atlas_content.json'
        self.atlas = load_json(atlas_path)
        self.editor.SOURCE_TITLES.update({row['id']: row['title'] for row in self.atlas['references']
                                          if row['id'] in ('S1', 'S2', 'S3')})
        self.inputs.add(atlas_path)
        self.plates = {str(p['id']): p for p in self.atlas['plates']}
        assert list(self.plates) == [f'{n:02d}' for n in range(1, 25)]

        supplement_py = self.engine / 'v2/new_figures.py'
        supplement_tree = python_tree(supplement_py)
        titles = literal_assignment(supplement_tree, 'TITLES')
        explanations = self.atlas_transform(literal_assignment(supplement_tree, 'explanations'))
        self.supplements = [dict(id=fid, title=self.atlas_clean(titles[fid], 'title'),
                                 paragraphs=explanations[fid])
                            for fid in ['N01', 'N02', 'N03', 'N04']]
        self.inputs.add(supplement_py)
        extra_path = self.root / 'metadata/o5g-figures.json'
        self.supplements.extend(load_json(extra_path)['plates'])
        self.inputs.add(extra_path)
        self.figure_titles = {fid: p['title'] for fid, p in self.plates.items()}
        self.figure_titles.update({p['id']: p['title'] for p in self.supplements})

        build_py = self.engine / 'build_papers.py'
        paper_env = isolated_functions(python_tree(build_py), ['section_title'], {'re': re})
        self.section_title = paper_env['section_title']
        self.inputs.add(build_py)

        notes_py = self.engine / 'v2/build_edition.py'
        self.figure_notes = literal_assignment(python_tree(notes_py), 'FIGURE_NOTES')
        self.figure_notes.update({plate['id']: 'το σχήμα περιγράφει πρόταση και τον αντίστοιχο έλεγχο.'
                                  for plate in self.supplements if plate['id'] >= 'N05'})
        self.inputs.add(notes_py)
        self.volume_py = self.r2 / 'volume.py'
        self.volume_tree = python_tree(self.volume_py)
        self.inputs.add(self.volume_py)

        manifest_path = self.root / 'metadata/manifest.json'
        self.manifest = load_json(manifest_path)
        self.inputs.add(manifest_path)
        self.order = [item['id'] for item in self.manifest['items'] if item['id'] != 'ATLAS']
        assert self.order[-1] == 'CHANGES'

    def prose(self, text: str, inline: bool = False, atlas: bool = False) -> str:
        """Use precisely the PDF's selected inline math table, without rewriting."""
        value = str(text)
        if atlas:
            value = self.atlas_clean(value)
        if inline:
            value = html.unescape(value)
            def substitute(match: re.Match) -> str:
                self.inline_count += 1
                return '$' + self.presentation_tex(self.inline_table[match.group(0)]) + '$'
            value = self.inline_pattern.sub(substitute, value)
        if PRIVATE.search(value):
            raise ValueError('Private URL in published prose')
        return value

    def math(self, eq: dict, context: str, number: int | None = None) -> str:
        raw = eq['tex']
        presented = self.presentation_tex(raw)
        self.equations.append(dict(context=context, number=number,
                                   authored_sha256=sha256_bytes(raw.encode('utf-8')),
                                   presented_sha256=sha256_bytes(presented.encode('utf-8')),
                                   localized=raw != presented))
        return '$$\n' + presented + '\n$$'

    def image(self, fid: str, location: Path, number: int | None = None) -> str:
        fid = str(fid).zfill(2)
        prefix = '../figures/' if location.parent.name == 'papers' else 'figures/'
        target = prefix + fid + '.svg'
        alt = f'Σχήμα {number}: {self.figure_titles[fid]}' if number is not None else f'{fid} · {self.figure_titles[fid]}'
        self.figure_links.append({'document': location.relative_to(self.destination).as_posix(),
                                  'figure': fid, 'target': target})
        return f'![{escape_label(alt)}]({target})'

    def references(self, references: list[dict], heading: str) -> list[str]:
        if not references:
            return []
        out = ['## ' + heading]
        for ref in references:
            label = f"[{ref.get('id', '')}] {ref.get('title', '')}"
            url = str(ref.get('url', ''))
            if PRIVATE.search(url) or PRIVATE.search(label):
                raise ValueError('Private bibliography link')
            if url.startswith(('https://', 'http://')):
                out.append(f'[{escape_label(label)}]({url})')
            else:
                out.append(label)
            if ref.get('note'):
                out.append(self.prose(ref['note']))
        return out

    def write(self, path: Path, blocks: list[str]) -> None:
        text = '\n\n'.join(str(x) for x in blocks if x is not None and str(x) != '') + '\n'
        if PRIVATE.search(text):
            raise ValueError(f'Private link in {path.name}')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding='utf-8')
        self.outputs.append(path)

    def paper(self, pid: str) -> None:
        source = self.raw / f'{pid}.json'
        data = load_json(source)
        self.inputs.add(source)
        path = self.destination / 'papers' / f'{pid}.md'
        kind = 'ΠΑΡΑΡΤΗΜΑ' if pid in {'R00', 'L00'} else 'ΤΕΧΝΙΚΟ ΑΡΘΡΟ'
        out = [f'{kind} {pid} · ΚΑΙΡΟΣ',
               '# ' + self.prose(data['title'])]
        if data.get('subtitle'):
            out.append(self.prose(data['subtitle']))
        out.append('Στέφανος Κορνήλιος Μίτσης Ποιτίδης · Ο5γ · 1 Δεκεμβρίου 2026')
        if data.get('research_status'):
            out.append(data['research_status'])
        if data.get('evidence_scale'):
            out.append(data['evidence_scale'])
        out.append('## Περίληψη')
        out.extend(self.prose(p, inline=True) for p in text_items(data.get('abstract', '')))
        keywords = data.get('keywords', [])
        if keywords:
            value = keywords if isinstance(keywords, str) else ' · '.join(map(str, keywords))
            out.append('Λέξεις κλειδιά: ' + self.prose(value))
        eq_count = 0
        figures: dict[str, int] = {}
        repeats = 0
        for index, section in enumerate(data.get('sections', []), 1):
            out.append('## ' + self.section_title(index, self.prose(section['title'])))
            out.extend(self.prose(p, inline=True) for p in text_items(section.get('paragraphs')))
            for eq in section.get('equations', []):
                eq_count += 1
                out.append(self.math(eq, pid, eq_count))
                out.append(f'({pid}.{eq_count})')
                if eq.get('note'):
                    out.append(self.prose(eq['note'], inline=True))
            for table in section.get('tables', []):
                if table.get('title'):
                    out.append('### ' + table['title'])
                def row(items):
                    cells = [self.prose(str(x)).replace('|', r'\|').replace('\n', '<br>') for x in items]
                    return '| ' + ' | '.join(cells) + ' |'
                header = table['headers']
                if any(len(cells) != len(header) for cells in table['rows']):
                    raise ValueError(f'{pid}: malformed table')
                out.append('\n'.join([row(header), row(['---']*len(header)), *(row(cells) for cells in table['rows'])]))
                if table.get('caption'):
                    out.append(self.prose(table['caption']))
            bullets = text_items(section.get('bullets'))
            if bullets:
                out.append('\n'.join('- ' + self.prose(p, inline=True) for p in bullets))
            steps = text_items(section.get('algorithm'))
            if steps:
                out.append('### Διαδικασία')
                out.append('\n'.join((f'{n}. ' if len(steps) > 1 else '') + self.prose(p, inline=True)
                                     for n, p in enumerate(steps, 1)))
            for requested in section.get('figure_ids', []):
                fid = str(requested).zfill(2)
                if fid in figures:
                    out.append(f'Βλ. σχήμα {figures[fid]}.')
                    repeats += 1
                    continue
                fig_count = len(figures) + 1
                figures[fid] = fig_count
                out.append(self.image(fid, path, fig_count))
                caveat = self.figure_notes.get(fid, 'οι καμπύλες είναι σχηματικές, εκτός όπου σημειώνεται διαφορετικά.')
                caption = (f'Σχήμα {fig_count}. {self.figure_titles[fid]}. Αναπαραγωγή του διαγράμματος {fid} '
                           f'από τον Άτλαντα Καιρού· {caveat}')
                out.append(caption)
        out.extend(self.references(data.get('references', []), 'Βιβλιογραφία και πηγές'))
        self.write(path, out)
        self.paper_stats.append(dict(id=pid, sections=len(data.get('sections', [])),
                                     equations=eq_count, figures=list(figures), repeated_figure_references=repeats))

    def atlas_markdown(self) -> None:
        data = self.atlas
        path = self.destination / 'atlas.md'
        glossary = self.editor.glossary_note()
        cover_count = f'{len(self.figure_titles)} θεματικές απεικονίσεις με τις αντίστοιχες μαθηματικές σχέσεις.'
        cover_caveat = literal_assignment(self.atlas_tree, 'cover_caveat', 'front')
        conventions = literal_argument(self.atlas_tree, 'front', 'Κύρια ερμηνεία:')
        map_caveat = literal_argument(self.atlas_tree, 'front', 'Οι αριθμοί είναι αναγνωριστικά')
        out = ['# ' + data['title'], data['subtitle'], 'Στέφανος Κορνήλιος Μίτσης Ποιτίδης · 1 Δεκεμβρίου 2026', glossary,
               self.prose(data['intro'], atlas=True), self.prose(cover_count, atlas=True),
               self.prose(cover_caveat, atlas=True), '## Σύμβολα και συμβάσεις',
               self.prose(conventions, atlas=True)]
        table = ['| Σύμβολο | Σημασία |', '| --- | --- |']
        for item in data['notation']:
            symbol = self.prose(item['symbol'], atlas=True).replace('|', '\\|').replace('\n', '<br>')
            meaning = self.prose(item['meaning'], atlas=True).replace('|', '\\|').replace('\n', '<br>')
            table.append(f'| {symbol} | {meaning} |')
        out.append('\n'.join(table))
        out.extend(['## Χάρτης του άτλαντα', self.prose(map_caveat, atlas=True)])
        out.append('\n'.join(f'- [{fid} · {escape_label(title)}](#plate-{fid.lower()})'
                             for fid, title in self.figure_titles.items()))
        for plate in data['plates']:
            fid = str(plate['id'])
            out.extend([f'<a id="plate-{fid.lower()}"></a>', '## ' + fid + ' · ' + plate['title']])
            if plate.get('tag'):
                out.append(self.prose(plate['tag'], atlas=True))
            out.append(self.prose(plate.get('summary', ''), atlas=True))
            out.append(self.image(fid, path))
            for eq in plate.get('equations', []):
                out.append(self.math(eq, 'ATLAS.' + fid))
                if eq.get('note'):
                    out.append(self.prose(eq['note'], atlas=True))
            notes = plate.get('notes', [])
            if notes:
                out.append('\n'.join('- ' + self.prose(note, atlas=True) for note in notes))
            out.append('Πηγή / αντιστοίχιση: ' + self.prose(plate.get('source', ''), atlas=True))
        out.append('## Αποφάσεις και εναλλακτικές')
        for decision in data.get('decisions', []):
            out.extend(['### ' + self.prose(decision['topic'], atlas=True),
                        'Κύρια επιλογή: ' + self.prose(decision['preferred'], atlas=True),
                        'Εναλλακτική: ' + self.prose(decision['alternative'], atlas=True)])
        out.extend(self.references(data.get('references', []), 'Πηγές και όρια τεκμηρίωσης'))
        # This position follows the published atlas: 01–24, end matter, N01–N04.
        for plate in self.supplements:
            fid = plate['id']
            out.extend([f'<a id="plate-{fid.lower()}"></a>', '## ' + fid + ' · ' + plate['title']])
            for key in ('tag', 'summary'):
                if plate.get(key):
                    out.append(self.prose(plate[key], atlas=True))
            out.append(self.image(fid, path))
            out.extend(self.prose(text, atlas=True) for text in plate.get('paragraphs', []))
            for eq in plate.get('equations', []):
                out.append(self.math(eq, 'ATLAS.' + fid))
                if eq.get('note'):
                    out.append(self.prose(eq['note'], atlas=True))
            if plate.get('notes'):
                out.append('\n'.join('- ' + self.prose(note, atlas=True) for note in plate['notes']))
            if plate.get('source'):
                out.append('Πηγή / αντιστοίχιση: ' + self.prose(plate['source'], atlas=True))
        self.write(path, out)

    def source(self) -> None:
        original = self.source_path
        raw = original.read_bytes()
        if PRIVATE.search(raw.decode('utf-8')):
            raise ValueError('Private source link: verbatim export would violate package rule')
        path = self.destination / 'papers/SRC.md'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        assert path.read_bytes() == raw
        self.inputs.add(original)
        self.outputs.append(path)

    def statements(self) -> None:
        source = self.root / 'metadata/author-statements.json'
        self.inputs.add(source)
        data = load_json(source)
        out = ['# ' + data['title'], data['author']]
        for block in data['blocks']:
            out.extend(['## ' + block['title'], block['text']])
        self.write(self.destination / 'papers/ACK.md', out)

    def changes(self) -> None:
        changes = self.root / 'metadata/o5g-changes.json'
        self.inputs.add(changes)
        rows = load_json(changes)
        out = ['# Αλλαγές Ο5β → Ο5γ']
        for heading, text in rows:
            out.extend(['## ' + heading, text])
        self.write(self.destination / 'papers/CHANGES.md', out)

    def audit(self, require_links: bool) -> dict:
        errors = []
        comparisons = []
        for output in self.outputs:
            data = output.read_text(encoding='utf-8')
            if PRIVATE.search(data):
                errors.append(f'{output.name}: private link')
            if '\ufffd' in data:
                errors.append(f'{output.name}: replacement character')
            if output.name != 'SRC.md':
                if data.count('$$') % 2:
                    errors.append(f'{output.name}: unbalanced display math')
            relative = output.relative_to(self.destination)
            original = self.root / relative
            equal = original.is_file() and original.read_bytes() == output.read_bytes()
            comparisons.append({'file': relative.as_posix(), 'matches_packaged': equal})
            if not equal and self.verify_published:
                errors.append(f'{relative.as_posix()}: differs from packaged Markdown')
        for link in self.figure_links:
            document = self.destination / link['document']
            resolved = (document.parent / link['target']).resolve()
            link['exists'] = resolved.is_file()
            if resolved.parent != self.destination / 'figures':
                errors.append(f'{link["document"]}: figure path escapes expected directory')
            if require_links and not resolved.is_file():
                errors.append(f'Missing diagram: {link["target"]}')
        actual_papers = {p['id'] for p in self.paper_stats}
        expected_papers = {p.stem for p in self.raw.glob('*.json')}
        if actual_papers != expected_papers:
            errors.append('Paper corpus differs from the published article JSONs')
        source_path = self.source_path
        copy_path = self.destination / 'papers/SRC.md'
        if copy_path.read_bytes() != source_path.read_bytes():
            errors.append('SRC differs from the edited Greek reading')
        audit = dict(
            edition='Καιρός Ο5γ · human-editable Markdown',
            article_count=len(actual_papers - {'R00', 'L00', 'OPEN', 'K00', 'FUTURE'} - {f'P{i}' for i in range(19,26)}),
            position_count=len(actual_papers & {f'P{i}' for i in range(19,26)}),
            appendix_count=len(actual_papers & {'R00', 'L00', 'OPEN'}), markdown_count=len(self.outputs),
            figure_count=len(self.figure_titles), figure_link_count=len(self.figure_links),
            inline_latex_occurrences=self.inline_count,
            display_equation_count=len(self.equations),
            active_presentation_localizations=sum(e['localized'] for e in self.equations),
            source_reading_matches=True, source_bytes=source_path.stat().st_size,
            source_sha256=sha256_bytes(source_path.read_bytes()),
            published_order=['ATLAS'] + self.order,
            atlas_order=list(self.plates) + ['DECISIONS', 'SOURCES'] + [p['id'] for p in self.supplements],
            papers=self.paper_stats, equations=self.equations, figure_links=self.figure_links,
            inputs={p.relative_to(self.root).as_posix(): sha256_bytes(p.read_bytes()) for p in sorted(self.inputs)},
            outputs={p.relative_to(self.destination).as_posix(): sha256_bytes(p.read_bytes()) for p in self.outputs},
            matches_packaged_markdown=all(c['matches_packaged'] for c in comparisons),
            markdown_comparison=comparisons,
            errors=errors,
        )
        (self.destination / 'editable-audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        return audit

    def build(self, require_links: bool = False) -> dict:
        self.destination.mkdir(parents=True, exist_ok=True)
        figure_destination = self.destination / 'figures'
        figure_destination.mkdir(parents=True, exist_ok=True)
        for fid in self.figure_titles:
            source = self.root / 'figures' / f'{fid}.svg'
            if not source.is_file():
                raise FileNotFoundError(f'Missing packaged diagram: {source.name}')
            shutil.copyfile(source, figure_destination / source.name)
            self.inputs.add(source)
        self.atlas_markdown()
        for pid in self.order:
            if pid == 'SRC':
                self.source()
            elif pid == 'ACK':
                self.statements()
            elif pid == 'CHANGES':
                self.changes()
            else:
                self.paper(pid)
        return self.audit(require_links)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', '--source-root', dest='source_root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--output', type=Path, help='Default: ROOT/rebuilt/markdown')
    parser.add_argument('--check-links', action='store_true')
    parser.add_argument('--verify-published', action='store_true',
                        help='Require each generated Markdown file to match the published edition.')
    args = parser.parse_args()
    output = args.output or args.source_root / 'rebuilt/markdown'
    report = Edition(args.source_root, output, verify_published=args.verify_published).build(True)
    print(json.dumps({key: report[key] for key in ['article_count', 'appendix_count', 'markdown_count', 'figure_count',
                     'figure_link_count', 'inline_latex_occurrences', 'display_equation_count',
                     'active_presentation_localizations', 'source_reading_matches', 'source_bytes',
                     'matches_packaged_markdown', 'errors']},
                     ensure_ascii=True, indent=2))
    raise SystemExit(bool(report['errors']))


if __name__ == '__main__':
    main()
