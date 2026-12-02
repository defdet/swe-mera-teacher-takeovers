"""Validate ZIP limits, CRCs and reconstructed production file hashes."""
import hashlib
import sys
import zipfile

with zipfile.ZipFile(sys.argv[1]) as z:
    entries = z.infolist()
    assert len({i.filename for i in entries}) == len(entries)
    assert max(i.file_size for i in entries) <= 104857600
    expected = dict(line.split('  ', 1)[::-1] for line in
                    z.read('inference/model_parts/SHA256SUMS').decode().splitlines())
    for name, wanted in expected.items():
        parts = sorted(i for i in z.namelist() if i.startswith('inference/model_parts/' + name + '.part'))
        assert parts == ['inference/model_parts/%s.part%04d' % (name, i) for i in range(len(parts))] and parts
        digest = hashlib.sha256()
        for part in parts:
            with z.open(part) as f:
                while chunk := f.read(1024 * 1024):
                    digest.update(chunk)
        assert digest.hexdigest() == wanted, name
        print(name, flush=True)
    for entry in entries:
        if not entry.filename.startswith('inference/model_parts/'):
            z.read(entry)
    print('PASS: %d entries; max %d bytes; %d reconstructed files' %
          (len(entries), max(i.file_size for i in entries), len(expected)))
