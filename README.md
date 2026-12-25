# Merged raw data columns

`merge.py` preserves the columns found in the source CSV files and adds
`season_code`, `div`, and `source_file`. The source headers can vary by league
and season; the table below documents the union in the current
`data/interim/raw_merged.parquet` file. Source values are retained as text.

For odds columns, `H`, `D`, and `A` mean home win, draw, and away win. A `C`
suffix indicates closing odds. Columns containing `>2.5` and `<2.5` are odds
for over and under 2.5 total goals, respectively. `AH` denotes Asian handicap;
the handicap line is stored separately from its odds.

| Column name | Description |
|---|---|
| `Div` | Source division or league code, such as `E0` or `D1`. |
| `Date` | Match date as supplied by the source. |
| `Time` | Match kickoff time as supplied by the source. |
| `HomeTeam` | Home team name as supplied by the source. |
| `AwayTeam` | Away team name as supplied by the source. |
| `FTHG` | Home team's full-time goals. |
| `FTAG` | Away team's full-time goals. |
| `FTR` | Full-time result code: home win (`H`), draw (`D`), or away win (`A`). |
| `HTHG` | Home team's half-time goals. |
| `HTAG` | Away team's half-time goals. |
| `HTR` | Half-time result code: home win (`H`), draw (`D`), or away win (`A`). |
| `Referee` | Referee name as supplied by the source. |
| `HS` | Home team's total shots. |
| `AS` | Away team's total shots. |
| `HST` | Home team's shots on target. |
| `AST` | Away team's shots on target. |
| `HF` | Fouls committed by the home team. |
| `AF` | Fouls committed by the away team. |
| `HC` | Home team's corner kicks. |
| `AC` | Away team's corner kicks. |
| `HY` | Yellow cards shown to the home team. |
| `AY` | Yellow cards shown to the away team. |
| `HR` | Red cards shown to the home team. |
| `AR` | Red cards shown to the away team. |
| `B365H` | `B365` provider full-time home-win odds. |
| `B365D` | `B365` provider full-time draw odds. |
| `B365A` | `B365` provider full-time away-win odds. |
| `BWH` | `BW` provider full-time home-win odds. |
| `BWD` | `BW` provider full-time draw odds. |
| `BWA` | `BW` provider full-time away-win odds. |
| `IWH` | `IW` provider full-time home-win odds. |
| `IWD` | `IW` provider full-time draw odds. |
| `IWA` | `IW` provider full-time away-win odds. |
| `PSH` | `PS` provider full-time home-win odds. |
| `PSD` | `PS` provider full-time draw odds. |
| `PSA` | `PS` provider full-time away-win odds. |
| `WHH` | `WH` provider full-time home-win odds. |
| `WHD` | `WH` provider full-time draw odds. |
| `WHA` | `WH` provider full-time away-win odds. |
| `VCH` | `VC` provider full-time home-win odds. |
| `VCD` | `VC` provider full-time draw odds. |
| `VCA` | `VC` provider full-time away-win odds. |
| `MaxH` | Maximum reported full-time home-win odds across providers. |
| `MaxD` | Maximum reported full-time draw odds across providers. |
| `MaxA` | Maximum reported full-time away-win odds across providers. |
| `AvgH` | Average reported full-time home-win odds across providers. |
| `AvgD` | Average reported full-time draw odds across providers. |
| `AvgA` | Average reported full-time away-win odds across providers. |
| `B365>2.5` | `B365` provider odds for over 2.5 total goals. |
| `B365<2.5` | `B365` provider odds for under 2.5 total goals. |
| `P>2.5` | `P` provider odds for over 2.5 total goals. |
| `P<2.5` | `P` provider odds for under 2.5 total goals. |
| `Max>2.5` | Maximum reported odds for over 2.5 total goals. |
| `Max<2.5` | Maximum reported odds for under 2.5 total goals. |
| `Avg>2.5` | Average reported odds for over 2.5 total goals. |
| `Avg<2.5` | Average reported odds for under 2.5 total goals. |
| `AHh` | Asian handicap line for the home team. |
| `B365AHH` | `B365` provider odds for the home team's Asian handicap. |
| `B365AHA` | `B365` provider odds for the away team's Asian handicap. |
| `PAHH` | `P` provider odds for the home team's Asian handicap. |
| `PAHA` | `P` provider odds for the away team's Asian handicap. |
| `MaxAHH` | Maximum reported odds for the home team's Asian handicap. |
| `MaxAHA` | Maximum reported odds for the away team's Asian handicap. |
| `AvgAHH` | Average reported odds for the home team's Asian handicap. |
| `AvgAHA` | Average reported odds for the away team's Asian handicap. |
| `B365CH` | `B365` provider closing home-win odds. |
| `B365CD` | `B365` provider closing draw odds. |
| `B365CA` | `B365` provider closing away-win odds. |
| `BWCH` | `BW` provider closing home-win odds. |
| `BWCD` | `BW` provider closing draw odds. |
| `BWCA` | `BW` provider closing away-win odds. |
| `IWCH` | `IW` provider closing home-win odds. |
| `IWCD` | `IW` provider closing draw odds. |
| `IWCA` | `IW` provider closing away-win odds. |
| `PSCH` | `PS` provider closing home-win odds. |
| `PSCD` | `PS` provider closing draw odds. |
| `PSCA` | `PS` provider closing away-win odds. |
| `WHCH` | `WH` provider closing home-win odds. |
| `WHCD` | `WH` provider closing draw odds. |
| `WHCA` | `WH` provider closing away-win odds. |
| `VCCH` | `VC` provider closing home-win odds. |
| `VCCD` | `VC` provider closing draw odds. |
| `VCCA` | `VC` provider closing away-win odds. |
| `MaxCH` | Maximum reported closing home-win odds across providers. |
| `MaxCD` | Maximum reported closing draw odds across providers. |
| `MaxCA` | Maximum reported closing away-win odds across providers. |
| `AvgCH` | Average reported closing home-win odds across providers. |
| `AvgCD` | Average reported closing draw odds across providers. |
| `AvgCA` | Average reported closing away-win odds across providers. |
| `B365C>2.5` | `B365` provider closing odds for over 2.5 total goals. |
| `B365C<2.5` | `B365` provider closing odds for under 2.5 total goals. |
| `PC>2.5` | `P` provider closing odds for over 2.5 total goals. |
| `PC<2.5` | `P` provider closing odds for under 2.5 total goals. |
| `MaxC>2.5` | Maximum reported closing odds for over 2.5 total goals. |
| `MaxC<2.5` | Maximum reported closing odds for under 2.5 total goals. |
| `AvgC>2.5` | Average reported closing odds for over 2.5 total goals. |
| `AvgC<2.5` | Average reported closing odds for under 2.5 total goals. |
| `AHCh` | Closing Asian handicap line for the home team. |
| `B365CAHH` | `B365` provider closing odds for the home team's Asian handicap. |
| `B365CAHA` | `B365` provider closing odds for the away team's Asian handicap. |
| `PCAHH` | `P` provider closing odds for the home team's Asian handicap. |
| `PCAHA` | `P` provider closing odds for the away team's Asian handicap. |
| `MaxCAHH` | Maximum reported closing odds for the home team's Asian handicap. |
| `MaxCAHA` | Maximum reported closing odds for the away team's Asian handicap. |
| `AvgCAHH` | Average reported closing odds for the home team's Asian handicap. |
| `AvgCAHA` | Average reported closing odds for the away team's Asian handicap. |
| `season_code` | Season identifier derived from the source file's parent directory, such as `2526`. |
| `div` | Division code derived from the source file name, such as `E0`. |
| `source_file` | Path, relative to the project root, of the source CSV. |
| `BFH` | `BF` provider full-time home-win odds. |
| `BFD` | `BF` provider full-time draw odds. |
| `BFA` | `BF` provider full-time away-win odds. |
| `1XBH` | `1XB` provider full-time home-win odds. |
| `1XBD` | `1XB` provider full-time draw odds. |
| `1XBA` | `1XB` provider full-time away-win odds. |
| `BFEH` | `BFE` provider full-time home-win odds. |
| `BFED` | `BFE` provider full-time draw odds. |
| `BFEA` | `BFE` provider full-time away-win odds. |
| `BFE>2.5` | `BFE` provider odds for over 2.5 total goals. |
| `BFE<2.5` | `BFE` provider odds for under 2.5 total goals. |
| `BFEAHH` | `BFE` provider odds for the home team's Asian handicap. |
| `BFEAHA` | `BFE` provider odds for the away team's Asian handicap. |
| `BFCH` | `BF` provider closing home-win odds. |
| `BFCD` | `BF` provider closing draw odds. |
| `BFCA` | `BF` provider closing away-win odds. |
| `1XBCH` | `1XB` provider closing home-win odds. |
| `1XBCD` | `1XB` provider closing draw odds. |
| `1XBCA` | `1XB` provider closing away-win odds. |
| `BFECH` | `BFE` provider closing home-win odds. |
| `BFECD` | `BFE` provider closing draw odds. |
| `BFECA` | `BFE` provider closing away-win odds. |
| `BFEC>2.5` | `BFE` provider closing odds for over 2.5 total goals. |
| `BFEC<2.5` | `BFE` provider closing odds for under 2.5 total goals. |
| `BFECAHH` | `BFE` provider closing odds for the home team's Asian handicap. |
| `BFECAHA` | `BFE` provider closing odds for the away team's Asian handicap. |
| `BFDH` | `BFD` provider full-time home-win odds. |
| `BFDD` | `BFD` provider full-time draw odds. |
| `BFDA` | `BFD` provider full-time away-win odds. |
| `BMGMH` | `BMGM` provider full-time home-win odds. |
| `BMGMD` | `BMGM` provider full-time draw odds. |
| `BMGMA` | `BMGM` provider full-time away-win odds. |
| `BVH` | `BV` provider full-time home-win odds. |
| `BVD` | `BV` provider full-time draw odds. |
| `BVA` | `BV` provider full-time away-win odds. |
| `CLH` | `CL` provider full-time home-win odds. |
| `CLD` | `CL` provider full-time draw odds. |
| `CLA` | `CL` provider full-time away-win odds. |
| `LBH` | `LB` provider full-time home-win odds. |
| `LBD` | `LB` provider full-time draw odds. |
| `LBA` | `LB` provider full-time away-win odds. |
| `BFDCH` | `BFD` provider closing home-win odds. |
| `BFDCD` | `BFD` provider closing draw odds. |
| `BFDCA` | `BFD` provider closing away-win odds. |
| `BMGMCH` | `BMGM` provider closing home-win odds. |
| `BMGMCD` | `BMGM` provider closing draw odds. |
| `BMGMCA` | `BMGM` provider closing away-win odds. |
| `BVCH` | `BV` provider closing home-win odds. |
| `BVCD` | `BV` provider closing draw odds. |
| `BVCA` | `BV` provider closing away-win odds. |
| `CLCH` | `CL` provider closing home-win odds. |
| `CLCD` | `CL` provider closing draw odds. |
| `CLCA` | `CL` provider closing away-win odds. |
| `LBCH` | `LB` provider closing home-win odds. |
| `LBCD` | `LB` provider closing draw odds. |
| `LBCA` | `LB` provider closing away-win odds. |
| `HxG` | Home team's expected goals as reported by the source. |
| `AxG` | Away team's expected goals as reported by the source. |
| `PPH` | `PP` provider full-time home-win odds. |
| `PPD` | `PP` provider full-time draw odds. |
| `PPA` | `PP` provider full-time away-win odds. |
| `SKBH` | `SKB` provider full-time home-win odds. |
| `SKBD` | `SKB` provider full-time draw odds. |
| `SKBA` | `SKB` provider full-time away-win odds. |
| `PPCH` | `PP` provider closing home-win odds. |
| `PPCD` | `PP` provider closing draw odds. |
| `PPCA` | `PP` provider closing away-win odds. |
| `SKBCH` | `SKB` provider closing home-win odds. |
| `SKBCD` | `SKB` provider closing draw odds. |
| `SKBCA` | `SKB` provider closing away-win odds. |