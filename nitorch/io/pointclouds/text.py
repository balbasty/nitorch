"""Point clouds stored in delimited text files.

Format
------
* One point per line: `x y z [s1 s2 ...]`, in world (RAS, mm) space.
* Delimiter: comma, tab, or whitespace (auto-detected per file).
* Lines starting with `#` (and trailing `# ...`) are comments.
* An optional header line (first non-comment line containing a
  non-numeric token) names the columns. Columns beyond the first
  three become scalars, named after the header (or `col3`, `col4`,
  ... without header).

Stored coordinates are world coordinates: `data() == fdata()` and
`affine` is the identity. When saving with a non-identity `affine`,
the (world) coordinates are written. The writer always emits a header
line and uses `,` for `.csv`, a tab for `.tsv`, and the delimiter of the
source file (or a space) otherwise.
"""
import os
import numpy as np
from .mapping import MappedPointCloud, _numpy_dtype
from .readers import reader_classes
from .writers import writer_classes


def _detect_delimiter(line):
    if ',' in line:
        return ','
    if '\t' in line:
        return '\t'
    return None  # whitespace


def _split(line, delimiter):
    return [tok.strip() for tok in line.split(delimiter)]


def _is_number(tok):
    try:
        float(tok)
        return True
    except ValueError:
        return False


class TextPointCloud(MappedPointCloud):
    """Point cloud stored in a delimited text file."""

    @classmethod
    def possible_extensions(cls):
        return ('.txt', '.csv', '.tsv', '.xyz')

    def _load(self, file_like):
        if hasattr(file_like, 'read'):
            text = file_like.read()
        else:
            with open(file_like, 'rb') as f:
                text = f.read()
        if isinstance(text, bytes):
            if b'\0' in text[:1024]:
                raise self.FailedReadError('Binary file')
            text = text.decode('utf-8')

        header = None
        delimiter = None
        rows = []
        for line in text.splitlines():
            line = line.split('#', 1)[0].strip()
            if not line:
                continue
            if delimiter is None and not rows:
                delimiter = _detect_delimiter(line)
            tokens = _split(line, delimiter)
            if not rows and header is None and \
                    not all(_is_number(t) for t in tokens):
                header = tokens
                continue
            rows.append([float(t) for t in tokens])

        ncol = len(rows[0]) if rows else (len(header) if header else 3)
        if any(len(row) != ncol for row in rows):
            raise self.FailedReadError('Inconsistent number of columns')
        if ncol < 3:
            raise self.FailedReadError('Expected at least 3 columns')
        if header is not None and len(header) != ncol:
            raise self.FailedReadError('Header and data have different '
                                       'number of columns')
        table = np.asarray(rows, dtype=np.float64).reshape([-1, ncol])

        names = header or ['x', 'y', 'z'] + [f'col{i}' for i in range(3, ncol)]
        self._points = table[:, :3]
        self._scalars = {name: table[:, i]
                         for i, name in enumerate(names[3:], start=3)}
        self._metadata = {'delimiter': delimiter, 'header': header}

    @classmethod
    def _default_delimiter(cls, file_like):
        if isinstance(file_like, (str, os.PathLike)):
            ext = os.path.splitext(str(file_like))[1].lower()
            if ext == '.csv':
                return ','
            if ext == '.tsv':
                return '\t'
        return ' '

    @classmethod
    def _write(cls, file_like, world, affine, scalars, metadata):
        # .csv/.tsv impose their delimiter; else use the original one
        delimiter = cls._default_delimiter(file_like)
        if delimiter == ' ':
            delimiter = metadata.get('delimiter', None) or ' '
        dtype = _numpy_dtype(metadata['dtype'])
        fmt = '%.9g' if dtype.itemsize <= 4 else '%.17g'

        header = list(metadata.get('header', None) or [])[:3] or ['x', 'y', 'z']
        columns = [np.asarray(world)]
        for key, val in scalars.items():
            val = np.asarray(val).reshape([len(world), -1])
            if val.shape[1] == 1:
                header.append(key)
            else:
                header.extend(f'{key}_{k}' for k in range(val.shape[1]))
            columns.append(val.astype(np.float64))
        table = np.concatenate(columns, axis=1)

        lines = [delimiter.join(header)]
        for row in table:
            lines.append(delimiter.join(fmt % v for v in row))
        text = '\n'.join(lines) + '\n'
        if hasattr(file_like, 'write'):
            file_like.write(text)
        else:
            with open(file_like, 'w') as f:
                f.write(text)


reader_classes.append(TextPointCloud)
writer_classes.append(TextPointCloud)
