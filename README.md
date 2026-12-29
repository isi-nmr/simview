# Sim View

Sim View is a lightweight desktop viewer for pulse-sequence simulation outputs from Bruker ParaVision-style simulations and NMRScopeB exports.

It is intended for quick inspection of RF, gradient, and derived channels during pulse-sequence development.

## Features
- Load Bruker simulation folders and NMRScopeB output folders
- Inspect RF and gradient channels in a synchronized time view
- Show derived gradient signals such as slew rate, trajectory, and duty cycle
- Export measurements to Excel
- Use either the GUI file picker or launch directly from the command line

## Source layout

- `simview_app/pulse_program/` reads ParaVision and TopSpin programs and
  supplies resolved records. Start with `ppg_source.py` for source and
  parameters and `ppg_preprocess.py` for preprocessing. `ppg_blocks.py`
  matches branches and `ppg_expressions.py` evaluates expressions.
  `ppg_execution.py` executes records and emits them to `record_sink`
  when streaming. `ppg_loop_navigation.py` selects loop iterations.
  `ppg_events.py` turns records into timed events using `ppg_rf.py`,
  `ppg_gradients.py`, `ppg_acquisition.py` and `ppg_signals.py`.
- `ProgramPreview` in `simview_app/schematic_execution.py` runs this
  pipeline for a schematic without loading Qt.
- `simview_app/schematic_rf.py` resolves shape durations before the plot
  places parallel pulses. `schematic_gradients.py` carries ramp levels
  across instructions. `trajectory.py` calculates the minima used by both
  the residual plot and the echo list.
- `simView.py`, `simview_app/interaction.py`, and `simview_app/schematic_*.py`
  handle the viewer, plots and interaction. `utils/` reads saved simulator
  output. The interpreter package needs no Qt widgets and does not
  evolve spin states.

## Requirements
- Python 3.12 or newer
- A working Qt desktop environment for `PyQt6`
- `poetry` for the recommended installation flow

## Installation with Poetry
1. Install Python 3.12+ and confirm it is available with `python --version`
2. Install Poetry from <https://python-poetry.org/docs/#installing-with-the-official-installer>
3. Install dependencies:

```bash
poetry install
```

4. Start the app:

```bash
poetry run python simView.py
```

## Manual Installation
1. Install Python 3.12+
2. Create and activate a virtual environment
3. Install the dependencies listed in `pyproject.toml`
4. Start the app from that environment:

```bash
python simView.py
```

## Usage
- Open the application and choose `File -> Open Folder`
- Select a simulation output folder containing either Bruker output or NMRScopeB output
- You can also launch the viewer directly for a specific folder:

```bash
python simView.py /path/to/simulation_folder
```

### Loading JSON Data Programmatically
```python
from simView import show_graphs_from_dict

import json

path = "/home/vitous/Documents/seqSim/scopeBNew/pulse_seq.json"
with open(path) as f:
    data = json.load(f)

show_graphs_from_dict(data)
```

## ParaVision Integration
For ParaVision integration, use the wrapper script included in this repository.

1. Run `./install_venv.sh` to create and populate a project-local `.venv`
2. Set `/path/to/script/run_simview.sh` as the viewer command in the ParaVision options menu
3. Wrapper stderr is logged to `simview_viewer_errors.log` inside the target simulation folder
4. Optional override:

```bash
SIMVIEW_ERROR_LOG=/path/to/file /path/to/script/run_simview.sh
```

When ParaVision launches the wrapper, choose **Signal Viewer** to load the simulated channels or **Full PPG** to open the compiled pulse-program schematic without loading the recorded signals.

### Pulse-program flow control

The syntax references are ParaVision 360 *Programming & Administration
Manual* §4.11.2.8 and TopSpin *Pulse Programming* chapters 8 and 9.
Full PPG recognizes numeric and named labels, counted loops, supported
parameter conditions and jumps, integer assignments with `=`, `+=`, `-=`,
`*=`, and `/=`, and TopSpin's `iu`, `du`, and `ru` counter commands.
In both loop views, `goto` can jump to an instruction with a numeric or
named label, including another jump or an `exit`. The preview ends at
the first exit it reaches.
ParaVision's parenthesized `if` uses the initial values established
before the first timed instruction. Quoted `if` conditions use the values
at the point where they execute, including assignments inside a loop.
Quoted runtime conditions can combine numeric expressions, comparisons,
and modulo with `!`, `&&`, and `||`. Numeric expressions support the
TopSpin relation constants and deterministic math functions listed in
§8.1.2–8.1.3. Randomized expressions require captured runtime values.
Quoted relations can run ordered numeric assignments, `if`/`else` branches,
and `while` loops. The `$d0`–`$d9` and `$b0`–`$b9` temporary variables exist
only within one quoted relation. The preview reports unsupported relation
statements at their source line.
Saved TopSpin source and recorded precompiled programs can contain relations
continued with `\`. The reader also joins unescaped wraps found in older stock
programs. A joined relation keeps its original opening line for navigation.
The `\n` separator in ParaVision and TopSpin macros emits sequential
instructions. Each instruction retains the macro call's source line.
Saved TopSpin `acqus` and `acqu2s`–`acqu9s` parameters can drive relations in
a local `pulseprogram` or `pulseprogram.precomp`. The reader converts pulse
durations and increment registers to seconds for timing calculations.
TopSpin's `id`/`dd`/`rd` and `ipu`/`dpu`/`rpu` commands update delay and
pulse durations after the delay carrying the command.
Loop-counter lists can reference a file in `lists/vc` by name or through
`$VCLIST`. Relations can use indexed entries, `.idx`, `.len`, and `.max`.
Index updates wrap around the length of the list.
TopSpin `go`/`gonp` use the saved scan count and show the receiver gate
after `DE`. `ze` enables dummy scans and `zd` suppresses them. Single-scan
`gosc`/`goscnp` use the same timing without a scan loop. Phase advancement
follows the selected command.
Explicit TopSpin `de1`, `depa`, `derx`, and `deadc` instructions and
relations use the saved spectrometer timings in microseconds. The preview
marks any missing subdelay as unresolved.
For `go`, `gonp`, `gosc`, and `goscnp`, the timing row marks each
known receiver preparation action at its offset before the ADC gate. These
markers are available as snap points in time measurement mode.
Explicit `adc` and `ACQ_START` open a gate at the acquisition point. A
separate `aq` supplies the wait. `rcyc`/`rcycnp` close the scan loop and
`eosc`/`eoscnp` finish one scan without adding a loop.
ParaVision's `ADC_INIT_` uses the saved `DE` for receiver preparation,
including the expanded form from `MRI.include`. `ADC_START_` and `AQ_`
each use the duration of their named job. `ADC_END_INFOTAG_` preserves
the programmed completion delay.
`SWITCH_` marks the receiver job selection at the start of its delay.
The marker shows the saved acquisition job's receiver gain when available.
ADC windows identify their job when a program has multiple receiver jobs.
Job titles resolve to their saved table rows even when the jobs are
reordered. When present, `ACQ_jobs_size` limits the preview to the
declared rows. Jobs with no logical channel are inactive.
ParaVision delay declarations and relations can read indexed numeric
fields from `ACQ_jobs` and `ACQ_RxFilterInfo`. Filter wait values retain
their stored microseconds, so the pulse program can convert them to
seconds as it does on the scanner. The manual's `minTime` spelling
resolves to the `waitTime` field.
ParaVision's `ADC_END_INFOTAG_` shows the four scan tags at receiver
completion, including when the macro is expanded by `MRI.include`. The
preview follows counter changes through the selected loop iteration and
marks `-1` tags as values supplied by an external real-time register.
ParaVision's `UPDATE_DYN_PARS_30u` shows the table switch, interactive
parameter update and receiver transaction request at their programmed
positions. Explicit commands use their existing delays, and the 30 µs
macro uses the timing defined in `MRI.include`. The preview uses the
loaded parameter values.
TopSpin's inline `list<receiverGain>` declarations show the requested gain
at each logical receiver change. The preview follows the list pointer
through loops and uses explicit indices without changing that pointer.
The scanner rounds each request to a supported gain.
Input waits such as `trigpe1` and `GRAD_SYNC` mark the programmed delay
and flag time measurements as approximate. A trigger-dependent jump shows
its input condition and destination in the schematic. TTL output changes
appear at the start of their delay, including the expanded `setrtp0` forms.
TopSpin's `suspend`, `autosuspend`, `calcsuspend` and `calcautosuspend`
mark where acquisition can pause. The timeline continues with the loaded
parameters and flags elapsed time as approximate because the wait for the
operator to resume is unknown. `stop_calc` and `resume_calc` mark
precalculation changes while preserving their programmed delays.
TopSpin `print` statements show warnings, errors and file destinations on
the timing row. Marks follow the branch taken by the preview, and tooltips
retain the message and its source line. The marks indicate the programmed
position because TopSpin can emit the text earlier during precalculation.
Previewing a file message leaves the destination on disk untouched.
Parallel receivers that share a pre-scan delay get separate ADC lanes.
Their acquisition waits overlap. Saved `MULEXPNO` receiver settings supply
individual gate durations when the linked experiments are available.
Explicit TopSpin `wr` commands mark the destination dataset and FID range
on the timing row. File-pointer commands work in `NBL` blocks, and the
`##` selector follows the saved `MULEXPNO` list.
ADC windows show the active memory buffer when `NBL` is greater than one.
`st` advances the buffer, `st0` selects the first buffer, and dummy scans
are tracked for each buffer.
Named delay and frequency lists can be inline or read from saved `vd` and
`f1`–`f8` files. The preview follows list increments and converts frequency
offsets from Hz or ppm using the channel's saved reference frequency.
Relations can read current list entries and change `.idx` while a loop runs.
Frequency values in relations use MHz when the channel reference is unambiguous.
The timing row also shows direct `fq=` changes, including carrier resets.
RF phase previews use `ph=` expressions and TopSpin `ip`, `dp`, and `rp` commands.
Pulse-program relations can read and overwrite the current phase-table entry.
`nsdone` follows the active acquisition buffer and starts at `-DS` for dummy scans.
Phase lists can be inline or read from saved `phase` files. A channel can
receive a phase during a delay, which a later pulse can inherit.
Gradient lists can contain inline scalars or vectors, and named gradient
tables can load from local JCAMP files. Built-in `step`, `sin`, `cos`,
`sinp`, `sin90`, `cos90`, and alternating polarity declarations generate
the requested sample count. Both dialects accept Gaussian declarations
such as `gauss5` for a 5% endpoint, and TopSpin accepts decimal levels
such as `gauss2.5`. TopSpin also supports `r1d`–`r3d` ramps.
The preview uses the ParaVision and TopSpin sample grids for `sinp`.
`igrad name` advances a legacy TopSpin gradient list and `zgrad name`
resets it to its first entry.
Inline modifiers such as `p1:gp1 * sin(100)` use the current entry of
the 100-point list to scale the shape. Older `grad{x | y | z}` commands
also accept TopSpin phase ramps and ParaVision waveform references such
as `EpiShape2(100,EpiShape2Size)`.
TopSpin `:gpN` shapes return to zero at the end of their delay when the
next gradient starts later.
In `grad_shape{shape() * vec[]}`, the same samples scale the three axes of
the selected gradient vector. Logical vectors follow the gradient matrix.
Declarations without an initializer can bind same-name method arrays. The
preview follows their list positions in collapsed and expanded loops.
Dynamic shimming commands show the selected coil vector and configured
ramp time on the timing row. Both `shim_ramp` and the older
`grad_ramp<shims,...>` leave the imaging-gradient traces unchanged.
Saved simulations use the archived shim vectors and prefer the
compiler's instruction and ramp durations when available.
ParaVision's `grad_zero_for_gs` sets the named gradient lists to zero
in 1D setup scans. `SETUP_GOTO` marks the end of one displayed setup cycle.
An explicit `rps_coord` in an `xyzb0` command rotates its three gradient
components using `ACQ_GradientMatrix`. The fourth component appears on
the B0 row in pulse-program units and follows the selected loop iteration.
B0 holds its final value until another B0 command and appears in packed
EPI readouts when the fourth waveform is available.
Saved simulations use the fourth compiler-table channel when present.
The preview can also evaluate the fourth source expression using the
saved method and acquisition parameters.
In `1u grad_shape<100u>{...}`, the next pulse-program instruction begins
after `1u` while the gradient samples span `100u`. The waveform holds its
final value until another gradient command takes over.
Parenthesized RF trains preserve serial pulses and delays on each channel.
Parallel trains use their global or reference-track alignment and advance
the diagram by the full duration of the group.
Continuous-wave and CPD decoupling appear as sustained RF intervals labeled
with their channel and configured CPD program. Acquisition-coupled intervals
end at the scan boundary or at an explicit `finally do` command.
TopSpin `mc` supports `FnQF`, `FnPH`, and `FnEA` dimensions in the order selected
by `aqseq`. `F0` can run on its own or repeat acquisitions at one indirect FID
position, which is shown on the ADC tooltip. `FnI` adds independently
navigable interleave loops inside its indirect dimension and counts them within
that dimension's saved `TD`. `FnPH` uses the saved `FnMODE`
for QSEQ, TPPI, States, or States-TPPI. FID and quadrature loops can be
navigated independently of scan loops. Echo and antiecho selections apply
the corresponding `calgrad` or `calclc` value. Legacy `:gpM` commands
use the saved axis amplitudes and available JCAMP gradient tables. Their
durations can be fixed (`10mp`), a pulse register, or a named pulse with a
multiplier (`gradPulse*3.33`).
A parenthesized legacy gradient such as `(p47:gp0)` can run on a parallel
track alongside RF. The preview aligns the tracks together and advances time
past the last track to finish.
TopSpin `gron0`–`gron31` apply the saved `GPX`, `GPY`, and `GPZ` levels,
including amplitude multipliers. The levels hold across subsequent delays
and pulses. `gron` switches levels immediately and `groff` switches them off
immediately in a TopSpin preview. ParaVision retains its configured ramp.
Relations such as `"gpz2=cnst23*l2"` update both rectangular and shaped
gradients at the point where they run, including inside navigable loops.
For indexed `mc` clauses, `FnTYPE=1` groups quadrature acquisitions by complex point.
`FnTYPE=2` uses the saved `nuslist` or the named `NUSLIST` and shows its order as
an independently navigable loop. `calclist` and `calphptr` set list and phase
pointers from the current point or quadrature index, wrapping at the table length.
Full-point and NUS previews group the two TPPI records at each point while
retaining the half-dwell increment. RF commands can add phase-table entries
and constant offsets, as in `p5:f1 ph5+ph6`.
For APSY projection acquisitions (`FnTYPE=3`), SimView loads the saved
`ProjAngle` values and `TD` to preview simultaneous indirect evolution.
Unsupported clauses and combinations are reported at the source line.
Assignments to delay and pulse variables use the value at each displayed event.
Timing expressions accept `n`, `u`, `m`, and `s` units, including `ns`, `us`, and `ms`.
Counted loops take their count at entry. A zero count skips the body when the
loop closer is unambiguous.
Backward jumps with an invariant bound and one unconditional counter step
can be collapsed and navigated like counted loops. With fixed shots per
segment, the segment and shot loops can be navigated independently. The
final segment shows only its executed shots. Other early exits execute as
explicit branches.
The preview reports unresolved conditions and stops at its instruction limit.
Comments, blank lines, and structural records do not consume the collapsed
diagram's display budget.
Hardware-triggered branches require input from the scanner or a capture.

## AlmaLinux / Qt Notes
- On AlmaLinux, especially over remote connections, Qt may fail to start with an `xcb` or `libxcb-cursor.so.0` error
- Install the missing system package:

```bash
sudo dnf install -y xcb-util-cursor
```

- If needed, also install:

```bash
sudo dnf install -y libxkbcommon-x11 mesa-libGL
```

## Testing
Run the full test suite with:

```bash
poetry run pytest
```

If you are using the local virtual environment directly:

```bash
.venv/bin/python -m pytest
```

Current tests cover:
- Core derived-signal logic
- Bruker parser loading against fixture data in `testData/mrScanSim`

## Acknowledgment
If Sim View contributes to your pulse-sequence development or related research, please consider acknowledging the infrastructure support that helped make this work possible:

`This work was supported by the core facility ISI-MR within the Czech-BioImaging large RI project (LM2023050), funded by the Ministry of Education, Youth and Sports of the Czech Republic.`

We would also be glad to hear about publications, presentations, or internal use cases where the tool proved helpful.

## Contact
Questions, feedback, and collaboration notes are welcome at `vitous@isibrno.cz`.
