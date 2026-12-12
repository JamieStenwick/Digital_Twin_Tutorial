"""
Interactive SAXS Data Merge Tool
Provides an interactive widget-based interface for merging SAXS data from multiple detectors.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors
import ipywidgets as widgets
from IPython.display import display, clear_output
import os


# Valid detector labels (ordered from lowest q to highest q)
VALID_DETECTORS = ['ESAXS', 'SAXS', 'MAXS', 'WAXS', 'WAXS-Mo']


def load_sample_folder(folder_path, detector_order):
    """
    Load all detector data from a sample folder.

    Parameters
    ----------
    folder_path : str
        Path to the sample folder containing all detector files
    detector_order : list of str
        List specifying which detector each file corresponds to, in filename order.
        Valid values: 'ESAXS', 'SAXS', 'MAXS', 'WAXS', 'WAXS-Mo'
        Example: ['ESAXS', 'SAXS', 'MAXS', 'WAXS', 'WAXS-Mo']

    Returns
    -------
    list of tuples
        Each tuple contains (detector_label, data_array) sorted by q-range
        (lowest q first, i.e., ESAXS -> SAXS -> MAXS -> WAXS -> WAXS-Mo)

    Example
    -------
    >>> # Files in folder: Experiment_0_0000.dat, Experiment_0_0004.dat, etc.
    >>> # Measured in order: ESAXS, SAXS, MAXS, WAXS, WAXS-Mo
    >>> datasets = load_sample_folder(
    ...     'path/to/silica_1/',
    ...     ['ESAXS', 'SAXS', 'MAXS', 'WAXS', 'WAXS-Mo']
    ... )
    """
    # Validate detector labels
    for det in detector_order:
        if det not in VALID_DETECTORS:
            raise ValueError(
                f"Invalid detector '{det}'. Must be one of: {VALID_DETECTORS}"
            )

    # Get all .dat files in the folder, sorted by name
    files = sorted([f for f in os.listdir(folder_path) if f.endswith('.dat')])

    if len(files) != len(detector_order):
        raise ValueError(
            f"Number of files ({len(files)}) doesn't match "
            f"detector_order length ({len(detector_order)})\n"
            f"Files found: {files}"
        )

    # Load each file with its detector label
    datasets_unsorted = []
    for filename, detector in zip(files, detector_order):
        filepath = os.path.join(folder_path, filename)
        data = load_dat_file(filepath)
        datasets_unsorted.append((detector, data, filename))
        print(f"Loaded {filename} as {detector}: {len(data)} points")

    # Sort by detector order (ESAXS first, then SAXS, etc.)
    detector_priority = {det: i for i, det in enumerate(VALID_DETECTORS)}
    datasets_sorted = sorted(datasets_unsorted, key=lambda x: detector_priority[x[0]])

    # Return with filenames: (label, data, filename)
    return [(det, data, filename) for det, data, filename in datasets_sorted]


class InteractiveMerger:
    """
    Interactive tool for merging SAXS data from 2-5 detector configurations.

    Parameters
    ----------
    datasets : list of tuples
        Each tuple contains (label, data) or (label, data, filename) where:
        - label: str, name of the detector (e.g., 'ESAXS', 'SAXS', 'MAXS')
        - data: numpy array with shape (N, 3) containing [q, I, dI] columns
        - filename: (optional) str, original filename for reference

    Example
    -------
    >>> datasets = [
    ...     ('ESAXS', esaxs_data),
    ...     ('SAXS', saxs_data),
    ...     ('MAXS', maxs_data),
    ... ]
    >>> merger = InteractiveMerger(datasets)
    >>> merger.display()
    """

    def __init__(self, datasets, figsize=(14, 6), sample_name=None):
        if len(datasets) < 2 or len(datasets) > 5:
            raise ValueError("Number of datasets must be between 2 and 5")

        # Normalize datasets to always have (label, data, filename)
        self.datasets = []
        for ds in datasets:
            if len(ds) == 2:
                label, data = ds
                filename = None
            else:
                label, data, filename = ds
            self.datasets.append((label, data, filename))

        self.n_datasets = len(self.datasets)
        self.figsize = figsize
        self.sample_name = sample_name
        self.colors = ['red', 'orange', 'green', 'blue', 'purple'][:self.n_datasets]

        # Combine all data
        self.combined_array = self._combine_all()
        self.n_points = len(self.combined_array)

        # Initialize cut positions (evenly spaced)
        self.n_cuts = self.n_datasets - 1
        self.cut_positions = [
            int(self.n_points * (i + 1) / self.n_datasets)
            for i in range(self.n_cuts)
        ]

        # Initialize scaling factors (one per dataset)
        self.scale_factors = [1.0] * self.n_datasets

        # Initialize visibility (all visible by default)
        self.visible = [True] * self.n_datasets

        # Initialize log-log setting (default True)
        self.use_loglog = True

        # Create widgets
        self._create_widgets()

        # Store merged data
        self.merged_data = None

    def _combine_all(self):
        """Combine all datasets into a single array with source identifier."""
        all_data = []

        for i, (label, data, filename) in enumerate(self.datasets):
            # Add identifier column
            ident = np.full((len(data), 1), i + 1)
            labeled_data = np.hstack([data, ident])
            all_data.append(labeled_data)

        combined = np.vstack(all_data)

        # Remove negative intensities
        combined = combined[combined[:, 1] > 0]

        # Sort by q
        combined = combined[np.argsort(combined[:, 0])]

        # Convert to log scale for q and I (keep dI and ident as is)
        log_combined = np.hstack([
            np.log10(combined[:, 0]).reshape(-1, 1),
            np.log10(combined[:, 1]).reshape(-1, 1),
            combined[:, 2].reshape(-1, 1),
            combined[:, 3].reshape(-1, 1)
        ])

        return log_combined

    def _create_widgets(self):
        """Create interactive widgets for cut positions and scaling."""
        # Visibility checkboxes with filename labels
        self.visibility_checkboxes = []
        self.filename_labels = []
        for i in range(self.n_datasets):
            label, data, filename = self.datasets[i]
            checkbox = widgets.Checkbox(
                value=True,
                description=f'{label}',
                indent=False,
                layout=widgets.Layout(width='100px')
            )
            checkbox.observe(self._on_visibility_change, names='value')
            self.visibility_checkboxes.append(checkbox)

            # Create filename label
            fname_text = filename if filename else '(no file)'
            fname_label = widgets.Label(
                value=fname_text,
                layout=widgets.Layout(width='200px')
            )
            self.filename_labels.append(fname_label)

        # Cut position sliders
        self.cut_sliders = []
        for i in range(self.n_cuts):
            label1 = self.datasets[i][0]
            label2 = self.datasets[i + 1][0]
            slider = widgets.IntSlider(
                value=self.cut_positions[i],
                min=1,
                max=self.n_points - 1,
                step=1,
                description=f'{label1}/{label2}:',
                continuous_update=True,
                style={'description_width': '100px'},
                layout=widgets.Layout(width='500px')
            )
            slider.observe(self._on_cut_change, names='value')
            self.cut_sliders.append(slider)

        # Scale factor sliders
        self.scale_sliders = []
        for i in range(self.n_datasets):
            label = self.datasets[i][0]
            slider = widgets.FloatSlider(
                value=1.0,
                min=0.1,
                max=10.0,
                step=0.01,
                description=f'{label} scale:',
                continuous_update=True,
                readout_format='.2f',
                style={'description_width': '100px'},
                layout=widgets.Layout(width='500px')
            )
            slider.observe(self._on_scale_change, names='value')
            self.scale_sliders.append(slider)

        # Trim sliders for start and end
        self.trim_start = widgets.IntSlider(
            value=0,
            min=0,
            max=50,
            step=1,
            description='Trim start:',
            continuous_update=True,
            style={'description_width': '100px'},
            layout=widgets.Layout(width='500px')
        )
        self.trim_start.observe(self._on_trim_change, names='value')

        self.trim_end = widgets.IntSlider(
            value=0,
            min=0,
            max=200,
            step=1,
            description='Trim end:',
            continuous_update=True,
            style={'description_width': '100px'},
            layout=widgets.Layout(width='500px')
        )
        self.trim_end.observe(self._on_trim_change, names='value')

        # Log-log checkbox
        self.loglog_checkbox = widgets.Checkbox(
            value=True,
            description='Log-Log (uncheck for Log-Linear)',
            indent=False,
            layout=widgets.Layout(width='300px')
        )
        self.loglog_checkbox.observe(self._on_loglog_change, names='value')

        # Save button and filename input
        self.filename_input = widgets.Text(
            value='merged_data',
            description='Filename:',
            style={'description_width': '100px'},
            layout=widgets.Layout(width='300px')
        )

        self.save_button = widgets.Button(
            description='Save Data',
            button_style='success',
            layout=widgets.Layout(width='150px')
        )
        self.save_button.on_click(self._on_save_click)

        self.output_dir = widgets.Text(
            value='.',
            description='Output dir:',
            style={'description_width': '100px'},
            layout=widgets.Layout(width='400px')
        )

        # Status label
        self.status_label = widgets.Label(value='')

        # Output area for plot
        self.plot_output = widgets.Output()

    def _on_cut_change(self, change):
        """Handle cut position slider changes."""
        for i, slider in enumerate(self.cut_sliders):
            self.cut_positions[i] = slider.value

        # Ensure cut positions are in order
        for i in range(1, len(self.cut_positions)):
            if self.cut_positions[i] <= self.cut_positions[i-1]:
                self.cut_positions[i] = self.cut_positions[i-1] + 1
                self.cut_sliders[i].value = self.cut_positions[i]

        self._update_plot()

    def _on_scale_change(self, change):
        """Handle scale factor slider changes."""
        for i, slider in enumerate(self.scale_sliders):
            self.scale_factors[i] = slider.value
        self._update_plot()

    def _on_trim_change(self, change):
        """Handle trim slider changes."""
        self._update_plot()

    def _on_visibility_change(self, change):
        """Handle visibility checkbox changes."""
        for i, checkbox in enumerate(self.visibility_checkboxes):
            self.visible[i] = checkbox.value
        self._update_plot()

    def _on_loglog_change(self, change):
        """Handle log-log checkbox changes."""
        self.use_loglog = self.loglog_checkbox.value
        self._update_plot()

    def _apply_cuts(self):
        """Apply current cut positions to get merged data."""
        arr = self.combined_array.copy()

        # Apply scaling factors
        for i in range(self.n_datasets):
            mask = arr[:, 3] == (i + 1)
            arr[mask, 1] += np.log10(self.scale_factors[i])  # log scale, so multiply = add

        # Create mask for which data to keep
        keep_mask = np.zeros(len(arr), dtype=bool)

        # Build list of visible dataset indices (1-indexed)
        visible_sources = [i + 1 for i in range(self.n_datasets) if self.visible[i]]

        if not visible_sources:
            # No datasets visible, return empty array
            return np.array([]).reshape(0, 4)

        # Calculate cut positions only between visible datasets
        # Map each visible dataset to its region
        visible_cuts = []
        for i in range(len(self.cut_positions)):
            # Only include cut if both adjacent datasets are visible
            if self.visible[i] and self.visible[i + 1]:
                visible_cuts.append(self.cut_positions[i])

        for row_idx in range(len(arr)):
            data_source = int(arr[row_idx, 3])

            # Skip if this dataset is not visible
            if data_source not in visible_sources:
                continue

            # Find which region this row is in (among visible datasets)
            visible_idx = visible_sources.index(data_source)

            # Determine which region this row falls into based on cut positions
            region = 0
            for cut_idx, cut_pos in enumerate(visible_cuts):
                if row_idx >= cut_pos:
                    region = cut_idx + 1

            # Keep if visible dataset index matches region
            if visible_idx == region:
                keep_mask[row_idx] = True

        merged = arr[keep_mask]

        # Apply trimming
        trim_start = self.trim_start.value
        trim_end = self.trim_end.value
        if len(merged) > 0:
            if trim_end > 0:
                merged = merged[trim_start:-trim_end]
            elif trim_start > 0:
                merged = merged[trim_start:]

        return merged

    def _update_plot(self):
        """Update the visualization."""
        with self.plot_output:
            clear_output(wait=True)

            fig, axes = plt.subplots(1, 2, figsize=self.figsize)

            # Build title prefix from sample name
            title_prefix = f"{self.sample_name} - " if self.sample_name else ""

            # Left plot: Raw data with cut lines
            ax1 = axes[0]
            for i, (label, data, filename) in enumerate(self.datasets):
                # Only plot if visible
                if not self.visible[i]:
                    continue
                # Apply scaling for display
                scaled_I = data[:, 1] * self.scale_factors[i]
                ax1.scatter(data[:, 0], scaled_I,
                           s=5, color=self.colors[i], label=label, alpha=0.7)

            # Draw vertical lines at cut positions (in q space)
            # Only draw cuts between visible datasets
            for i, cut_pos in enumerate(self.cut_positions):
                if self.visible[i] and self.visible[i + 1]:
                    if cut_pos < len(self.combined_array):
                        q_val = 10 ** self.combined_array[cut_pos, 0]
                        ax1.axvline(x=q_val, color='black', linestyle='--',
                                   linewidth=1.5, alpha=0.7)
                        ax1.text(q_val, ax1.get_ylim()[1], f'Cut {i+1}',
                                rotation=90, va='top', ha='right', fontsize=9)

            ax1.set_xlabel('Q ($\\AA^{-1}$)')
            ax1.set_ylabel('Intensity (a.u.)')
            if self.use_loglog:
                ax1.set_xscale('log')
            ax1.set_yscale('log')
            ax1.set_title(f'{title_prefix}Raw Data with Cut Positions')
            ax1.legend(loc='upper right', fontsize=9)
            ax1.grid(True, alpha=0.3)

            # Right plot: Merged data
            ax2 = axes[1]
            merged = self._apply_cuts()
            self.merged_data = merged

            if len(merged) > 0:
                # Color by source
                cm = plt.get_cmap('Set1')
                norm = colors.Normalize(vmin=1, vmax=self.n_datasets)

                q = 10 ** merged[:, 0]
                I = 10 ** merged[:, 1]

                ax2.scatter(q, I, c=cm(norm(merged[:, 3])), s=5, alpha=0.7)

                # Add legend for merged plot (only visible datasets)
                for i, (label, data, filename) in enumerate(self.datasets):
                    if self.visible[i]:
                        ax2.scatter([], [], c=cm(norm(i+1)), label=label, s=20)
                ax2.legend(loc='upper right', fontsize=9)

            ax2.set_xlabel('Q ($\\AA^{-1}$)')
            ax2.set_ylabel('Intensity (a.u.)')
            if self.use_loglog:
                ax2.set_xscale('log')
            ax2.set_yscale('log')
            ax2.set_title(f'{title_prefix}Merged Data ({len(merged)} points)')
            ax2.grid(True, alpha=0.3)

            plt.tight_layout()
            plt.show()

    def _on_save_click(self, button):
        """Handle save button click."""
        if self.merged_data is None:
            self.status_label.value = 'Error: No merged data to save'
            return

        output_dir = self.output_dir.value
        filename = self.filename_input.value

        # Create output directory if needed
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        # Convert back from log scale
        q = 10 ** self.merged_data[:, 0]
        I = 10 ** self.merged_data[:, 1]
        dI = self.merged_data[:, 2]

        save_data = np.hstack([
            q.reshape(-1, 1),
            I.reshape(-1, 1),
            dI.reshape(-1, 1)
        ])

        # Save as both txt and npy
        txt_path = os.path.join(output_dir, f'{filename}.txt')
        npy_path = os.path.join(output_dir, f'{filename}.npy')
        png_path = os.path.join(output_dir, f'{filename}.png')

        np.savetxt(txt_path, save_data, header='q(A-1)\tI(a.u.)\tdI')
        np.save(npy_path, save_data)

        # Save current figure
        with self.plot_output:
            plt.savefig(png_path, dpi=150, bbox_inches='tight')

        # Save cut positions for reproducibility
        config_path = os.path.join(output_dir, f'{filename}_config.txt')
        with open(config_path, 'w') as f:
            f.write('# Cut positions and scale factors\n')
            for i, pos in enumerate(self.cut_positions):
                f.write(f'cut_{i+1}: {pos}\n')
            for i, scale in enumerate(self.scale_factors):
                f.write(f'scale_{self.datasets[i][0]}: {scale}\n')
            f.write(f'trim_start: {self.trim_start.value}\n')
            f.write(f'trim_end: {self.trim_end.value}\n')

        self.status_label.value = f'Saved: {txt_path}, {npy_path}, {png_path}, {config_path}'

    def display(self):
        """Display the interactive widget interface."""
        # Organize widgets - checkboxes with filenames in rows
        checkbox_rows = []
        for i in range(self.n_datasets):
            row = widgets.HBox([
                self.visibility_checkboxes[i],
                self.filename_labels[i]
            ])
            checkbox_rows.append(row)

        visibility_box = widgets.VBox(
            [widgets.Label('Show/Hide Datasets (with filenames):')] + checkbox_rows,
            layout=widgets.Layout(margin='10px 0')
        )

        cut_box = widgets.VBox(
            [widgets.Label('Cut Positions:')] + self.cut_sliders,
            layout=widgets.Layout(margin='10px 0')
        )

        scale_box = widgets.VBox(
            [widgets.Label('Scale Factors:')] + self.scale_sliders,
            layout=widgets.Layout(margin='10px 0')
        )

        trim_box = widgets.VBox(
            [widgets.Label('Trim Data:'), self.trim_start, self.trim_end],
            layout=widgets.Layout(margin='10px 0')
        )

        plot_options_box = widgets.HBox(
            [widgets.Label('Plot Options:'), self.loglog_checkbox],
            layout=widgets.Layout(margin='10px 0')
        )

        save_box = widgets.HBox(
            [self.output_dir, self.filename_input, self.save_button],
            layout=widgets.Layout(margin='10px 0')
        )

        # Main layout
        controls = widgets.VBox([visibility_box, cut_box, scale_box, trim_box, plot_options_box, save_box, self.status_label])

        display(controls)
        display(self.plot_output)

        # Initial plot
        self._update_plot()

    def get_merged_data(self):
        """Return the current merged data array."""
        if self.merged_data is None:
            return None

        q = 10 ** self.merged_data[:, 0]
        I = 10 ** self.merged_data[:, 1]
        dI = self.merged_data[:, 2]

        return np.hstack([
            q.reshape(-1, 1),
            I.reshape(-1, 1),
            dI.reshape(-1, 1)
        ])


def load_dat_file(filepath):
    """
    Load a .dat file in the standard SAXS format.

    Parameters
    ----------
    filepath : str
        Path to the .dat file

    Returns
    -------
    numpy.ndarray
        Array with shape (N, 3) containing [q, I, dI] columns
    """
    with open(filepath) as f:
        q = []
        I = []
        dI = []
        start = 10000
        for i, line in enumerate(f):
            if 'q(A-1)' in line:
                start = i
            if i > start:
                splitted_line = [line[0:20], line[23:50], line[50:]]
                q.append(float(splitted_line[0]))
                I.append(float(splitted_line[1]))
                dI.append(float(splitted_line[2]))

        data = np.column_stack([q, I, dI])
    return data


def list_sample_files(folder_path):
    """
    List all .dat files in a sample folder to help determine detector order.

    Parameters
    ----------
    folder_path : str
        Path to the sample folder

    Returns
    -------
    list of str
        Sorted list of .dat filenames
    """
    files = sorted([f for f in os.listdir(folder_path) if f.endswith('.dat')])
    print(f"Found {len(files)} .dat files in {folder_path}:")
    for i, f in enumerate(files):
        print(f"  {i}: {f}")
    print(f"\nSpecify detector_order as a list of {len(files)} labels.")
    print(f"Valid labels: {VALID_DETECTORS}")
    return files
