"""Template generator: schema preservation, SMILES-as-ligand, empty MSA."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fullFold.config import Config
from fullFold.templates import (
    add_entity, alloc_ids, cmd_template, entity_dict, generate, read_records, Record,
)


TEMPLATE = {
    'name': 'receptor',
    'modelSeeds': [7, 11],
    'dialect': 'alphafold3',
    'version': 3,
    'bondedAtomPairs': [[['A', 1, 'CA'], ['A', 2, 'C']]],
    'userCCD': 'data_X\n',
    'sequences': [{
        'protein': {
            'id': 'A',
            'sequence': 'ACDE',
            'unpairedMsa': None,
            'pairedMsa': None,
        }
    }],
}


def test_the_kind_of_a_record_comes_from_the_file_not_from_the_string(tmp_path: Path):
    smi = tmp_path / 'x.smi'
    smi.write_text('CCCC butane\n')
    recs = read_records(smi)
    assert recs[0].kind == 'ligand_smiles'
    ligand = entity_dict(recs[0], 'B')['ligand']
    assert ligand['smiles'] == 'CCCC'
    assert 'sequence' not in ligand and 'unpairedMsa' not in ligand
    csv_ = tmp_path / 'x.csv'
    csv_.write_text('id,smiles\nl1,CCCC\n')
    assert entity_dict(read_records(csv_)[0], 'B')['ligand']['smiles'] == 'CCCC'
    # the same string in a FASTA is a protein, with empty MSAs so no data pipeline is needed
    fa = tmp_path / 'x.fasta'
    fa.write_text('>pep\nCCCC\n')
    recs = read_records(fa, 'protein')
    assert recs[0].kind == 'protein'
    protein = entity_dict(recs[0], 'B')['protein']
    assert protein['sequence'] == 'CCCC'
    assert (protein['unpairedMsa'], protein['pairedMsa'], protein['templates']) == ('', '', [])
    with pytest.raises(ValueError, match='ligands'):
        read_records(fa, 'ligand')  # a FASTA cannot hold one


def test_invalid_smiles_line_number(tmp_path: Path):
    pytest.importorskip('rdkit')
    rec = Record('ligand_smiles', 'bad', 'not_a_smiles_@@@', '', 1, 4)
    with pytest.raises(ValueError, match='line 4'):
        entity_dict(rec, 'B')


def test_adding_an_entity_leaves_the_template_alone():
    rec = Record('protein', 'binder', 'GGGG', 'a binder', 1, 1)
    out = add_entity(TEMPLATE, rec)
    assert out['modelSeeds'] == [7, 11]
    assert out['bondedAtomPairs'] == TEMPLATE['bondedAtomPairs']
    assert out['userCCD'] == TEMPLATE['userCCD']
    assert (out['dialect'], out['version']) == ('alphafold3', 3)
    orig = out['sequences'][0]['protein']
    assert orig['unpairedMsa'] is None and orig['id'] == 'A'
    added = out['sequences'][1]['protein']
    assert added['unpairedMsa'] == '' and added['pairedMsa'] == '' and added['id'] == 'B'
    # several copies take the next free chain ids
    dna = add_entity(TEMPLATE, Record('dna', 'd', 'AT', '', 2, 1))
    assert dna['sequences'][1]['dna']['id'] == ['B', 'C']
    assert alloc_ids({'A', 'B'}, 2) == ['C', 'D']
    with pytest.raises(ValueError, match='modelSeeds'):
        add_entity({'sequences': []}, Record('protein', 'x', 'AA', '', 1, 1))


def test_generate_one_per_record(tmp_path: Path):
    tmpl = {
        'name': 'receptor', 'modelSeeds': [7, 11], 'dialect': 'alphafold3', 'version': 3,
        'sequences': [{'protein': {'id': 'A', 'sequence': 'ACDE', 'unpairedMsa': '',
                                   'pairedMsa': '', 'templates': []}}],
    }
    recs = [Record('protein', 'p1', 'AA', '', 1, 1), Record('protein', 'p2', 'GG', '', 1, 2)]
    n, err = generate(tmpl, recs, tmp_path, 'receptor')
    assert n == 2 and not err
    files = sorted(tmp_path.glob('*.json'))
    assert len(files) == 2
    for f in files:
        doc = json.loads(f.read_text())
        assert doc['name'] == f.stem and doc['modelSeeds'] == [7, 11]
        try:
            from alphafold3.common import folding_input
            folding_input.Input.from_json(f.read_text())
        except ImportError:
            pass


def test_record_files_are_read_strictly(tmp_path: Path):
    def write(name, text):
        p = tmp_path / name
        p.write_text(text)
        return p

    # each FASTA record reports its own header line, and an empty file has no records
    fa = write('x.fa', '# note\n>first\nAAAA\nCC\n\n>second\nDDDD\n>third\nEEEE\n')
    recs = read_records(fa, 'protein')
    assert [(r.id_hint, r.line) for r in recs] == [('first', 2), ('second', 6), ('third', 8)]
    assert recs[0].payload == 'AAAACC'
    assert read_records(write('empty.fa', ''), 'protein') == []
    # a type that is not protein, rna or dna is an error, never silently a protein
    with pytest.raises(ValueError, match="unknown record type 'prtoein'"):
        read_records(fa, 'prtoein')
    with pytest.raises(ValueError, match=r"x\.csv:2: unknown record type 'peptide'"):
        read_records(write('x.csv', 'id,sequence,type\nx,AAAA,peptide\n'), 'protein')
    kinds = write('kinds.csv', 'id,sequence,type\na,AAAA,RNA\nb,CCCC,\nc,GGGG,dna\n')
    assert [r.kind for r in read_records(kinds, 'protein')] == ['rna', 'protein', 'dna']
    with pytest.raises(ValueError, match='both'):
        read_records(write('both.csv', 'sequence,smiles\nAAAA,CCCC\n'))
    # a count is a positive integer, and optional
    for count in ('0', '-2', 'two', '1.5'):
        bad = write('count.csv', f'id,sequence,count\na,AAAA,1\nb,CCCC,{count}\n')
        with pytest.raises(ValueError, match=r'count\.csv:3 count must be a positive integer'):
            read_records(bad, 'protein')
    assert read_records(write('nocount.csv', 'id,sequence\na,AAAA\n'), 'protein')[0].count == 1


def test_template_command_exits_cleanly_on_bad_input(tmp_path: Path):
    from fullFold.cli import main
    tpl = tmp_path / 'r.json'
    tpl.write_text(json.dumps({'name': 'r', 'modelSeeds': [1], 'sequences': []}))
    bad = tmp_path / 'x.csv'
    bad.write_text('id,sequence,count\na,AAAA,0\n')
    cfg = Config(template=tpl, records=bad, output_dir=tmp_path / 'out')
    with pytest.raises(SystemExit, match='count must be a positive integer'):
        cmd_template(cfg)
    with pytest.raises(SystemExit) as exc:  # --type is restricted by the parser
        main(['template', '--template', str(tpl), '--records', 'r.fa',
              '--output-dir', 'o', '--type', 'peptide'])
    assert exc.value.code == 2


def test_generate_externalizes_large_inline_assets_once(tmp_path: Path, monkeypatch):
    import sys
    import types

    seen_paths = []
    fi = types.ModuleType('alphafold3.common.folding_input')
    fi.Input = type('Input', (), {'from_json': staticmethod(
        lambda text, path=None: seen_paths.append(path))})
    for name, mod in (('alphafold3', types.ModuleType('alphafold3')),
                      ('alphafold3.common', types.ModuleType('alphafold3.common')),
                      ('alphafold3.common.folding_input', fi)):
        monkeypatch.setitem(sys.modules, name, mod)

    big_msa = '>q\nACDE\n' + '>h\nACDE\n' * 600
    big_pmsa = '>q\nACDE\n' + '>p\nACDE\n' * 600
    big_cif = 'data_tpl\n' + '# pad\n' * 800
    tmpl = {
        'name': 'receptor', 'modelSeeds': [1], 'dialect': 'alphafold3', 'version': 2,
        'sequences': [{'protein': {
            'id': 'A', 'sequence': 'ACDE', 'unpairedMsa': big_msa, 'pairedMsa': big_pmsa,
            'templates': [{'mmcif': big_cif, 'queryIndices': [0, 1], 'templateIndices': [0, 1]}],
        }}],
    }
    recs = [Record('protein', 'b1', 'AA', '', 1, 1), Record('protein', 'b2', 'GG', '', 1, 2)]
    out = tmp_path / 'jobs'
    n, err = generate(tmpl, recs, out, 'receptor')
    assert n == 2 and not err
    assert seen_paths == [out / 'receptor__b1.json', out / 'receptor__b2.json']
    # original dict is not mutated
    assert tmpl['sequences'][0]['protein']['unpairedMsa'] == big_msa
    docs = [json.loads(p.read_text()) for p in sorted(out.glob('*.json'))]
    assert len(docs) == 2
    p0, p1 = docs[0]['sequences'][0]['protein'], docs[1]['sequences'][0]['protein']
    assert 'unpairedMsa' not in p0 and 'pairedMsa' not in p0
    assert p0['unpairedMsaPath'] == p1['unpairedMsaPath']
    assert p0['pairedMsaPath'] == p1['pairedMsaPath']
    assert 'mmcif' not in p0['templates'][0]
    assert p0['templates'][0]['mmcifPath'] == p1['templates'][0]['mmcifPath']
    assert (out / p0['unpairedMsaPath']).read_text() == big_msa
    assert (out / p0['pairedMsaPath']).read_text() == big_pmsa
    assert (out / p0['templates'][0]['mmcifPath']).read_text() == big_cif
    # dialect v1 stays inline (AF3 v1 has no *Path fields)
    v1 = {**tmpl, 'version': 1}
    out_v1 = tmp_path / 'jobs_v1'
    n, err = generate(v1, recs[:1], out_v1, 'receptor')
    assert n == 1 and not err and not (out_v1 / '_template_assets').exists()
    doc_v1 = json.loads((out_v1 / 'receptor__b1.json').read_text())
    assert doc_v1['sequences'][0]['protein']['unpairedMsa'] == big_msa
    # if every record fails, newly created assets are cleaned up (while pre-existing ones stay)
    fi.Input = type('Input', (), {'from_json': staticmethod(
        lambda text, path=None: (_ for _ in ()).throw(ValueError('bad')))})
    out_fail = tmp_path / 'jobs_fail'
    n, err = generate(tmpl, recs[:1], out_fail, 'receptor')
    assert n == 0 and len(err) == 1 and not (out_fail / '_template_assets').exists()
    n, err = generate(tmpl, recs[:1], out, 'receptor')
    assert n == 0 and len(err) == 1 and (out / p0['unpairedMsaPath']).is_file()
