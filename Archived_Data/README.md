# Archived_Data

Put your Incucyte archive folder(s) in here (unzipped), e.g.

```
Archived_Data/
|-- MyExperiment/
    |-- Sample_Archive.icarch
    `-- EssenFiles/
        |-- PlateMaps/25.PlateMap
        `-- ScanData/<YYMM>/<DD>/<HHMM>/<vessel>/<Well>-<Position>-<Channel>.tif
```

The tool walks this folder recursively, so the exact nesting does not matter.
Several archives can sit side by side. Everything in here except this file is git-ignored.
