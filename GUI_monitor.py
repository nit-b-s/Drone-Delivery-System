"""Interactive desktop companion for Lab 05.

Place this file beside the your ``lab05.py`` and run:

    python lab05_app.py

The app imports ``simulate_delivery`` from the adjacent lab file. It does not
reimplement the engineering model; it only collects inputs, calls the student's
public interface, and presents the returned evidence.
"""

from __future__ import annotations

import csv
import importlib
import sys
import traceback
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure


APP_TITLE = "Drone Delivery Simulator"
LAB_FILENAME = "lab05.py"

COLORS = {
    "navy": "#0B2E59",
    "blue": "#0072BC",
    "cyan": "#00A6CE",
    "teal": "#008A9A",
    "green": "#2C9C69",
    "orange": "#E77728",
    "red": "#C94C4C",
    "ink": "#17212B",
    "muted": "#607286",
    "panel": "#F2F7FA",
    "line": "#D7E1E8",
    "white": "#FFFFFF",
}

PRESETS = {
    "Demonstration mission": {
        "waypoints": [(0, 0), (1200, 200), (2200, 900), (3400, 900), (4200, 200)],
        "airspeed": 12.0,
        "wind_x": 2.0,
        "wind_y": -1.0,
        "payload": 1.5,
        "capacity": 160.0,
        "initial": 92.0,
        "reserve": 20.0,
        "p_hover": 180.0,
        "c_drag": 0.08,
        "c_payload": 12.0,
    },
    "Short urban route": {
        "waypoints": [(0, 0), (400, 0), (700, 250), (400, 500), (0, 0)],
        "airspeed": 11.0,
        "wind_x": 1.0,
        "wind_y": 0.5,
        "payload": 0.8,
        "capacity": 100.0,
        "initial": 95.0,
        "reserve": 20.0,
        "p_hover": 180.0,
        "c_drag": 0.08,
        "c_payload": 12.0,
    },
    "Strong headwind": {
        "waypoints": [(0, 0), (1500, 0), (3000, 0)],
        "airspeed": 10.0,
        "wind_x": -5.0,
        "wind_y": 0.0,
        "payload": 2.0,
        "capacity": 100.0,
        "initial": 85.0,
        "reserve": 25.0,
        "p_hover": 180.0,
        "c_drag": 0.08,
        "c_payload": 12.0,
    },
    "Near-limit crosswind": {
        "waypoints": [(0, 0), (1000, 0), (2000, 0)],
        "airspeed": 10.0,
        "wind_x": 0.0,
        "wind_y": 9.5,
        "payload": 1.0,
        "capacity": 120.0,
        "initial": 90.0,
        "reserve": 20.0,
        "p_hover": 180.0,
        "c_drag": 0.08,
        "c_payload": 12.0,
    },
}


class ScrollableFrame(ttk.Frame):
    """A vertically scrollable ttk frame with cross-platform wheel support."""

    def __init__(self, parent, *, style="App.TFrame", **kwargs):
        super().__init__(parent, style=style, **kwargs)
        self.canvas = tk.Canvas(
            self,
            background=COLORS["panel"],
            highlightthickness=0,
            borderwidth=0,
        )
        self.scrollbar = ttk.Scrollbar(
            self, orient="vertical", command=self.canvas.yview
        )
        self.content = ttk.Frame(self.canvas, style=style)
        self.window_id = self.canvas.create_window(
            (0, 0), window=self.content, anchor="nw"
        )
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")

        self.content.bind("<Configure>", self._update_scrollregion)
        self.canvas.bind("<Configure>", self._match_content_width)

        # Bind on the whole scrollable area, including child input widgets.
        self.canvas.bind("<Enter>", self._activate_mousewheel, add="+")
        self.content.bind("<Enter>", self._activate_mousewheel, add="+")
        self.canvas.bind("<Leave>", self._schedule_mousewheel_release, add="+")

    def _update_scrollregion(self, _event=None):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _match_content_width(self, event):
        self.canvas.itemconfigure(self.window_id, width=event.width)

    def _activate_mousewheel(self, _event=None):
        self.bind_all("<MouseWheel>", self._on_mousewheel)
        self.bind_all("<Button-4>", self._on_linux_wheel_up)
        self.bind_all("<Button-5>", self._on_linux_wheel_down)

    def _schedule_mousewheel_release(self, _event=None):
        self.after_idle(self._release_mousewheel_if_outside)

    def _release_mousewheel_if_outside(self):
        widget = self.winfo_containing(self.winfo_pointerx(), self.winfo_pointery())
        while widget is not None:
            if widget == self:
                return
            widget = widget.master
        self.unbind_all("<MouseWheel>")
        self.unbind_all("<Button-4>")
        self.unbind_all("<Button-5>")

    def _on_mousewheel(self, event):
        if event.delta:
            direction = -1 if event.delta > 0 else 1
            self.canvas.yview_scroll(direction * 3, "units")
        return "break"

    def _on_linux_wheel_up(self, _event=None):
        self.canvas.yview_scroll(-3, "units")
        return "break"

    def _on_linux_wheel_down(self, _event=None):
        self.canvas.yview_scroll(3, "units")
        return "break"


class DroneDeliveryApp(tk.Tk):
    """Tk application that drives the public interface in an adjacent lab05.py."""

    REQUIRED_RESULT_KEYS = {
        "distances",
        "ground_speeds",
        "times",
        "cumulative_time",
        "segment_energy_wh",
        "cumulative_energy_wh",
        "charge_percent",
        "total_distance",
        "total_time",
        "total_energy_wh",
        "final_charge",
        "minimum_capacity_wh",
        "reserve_charge",
        "can_complete",
    }

    def __init__(self) -> None:
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("1440x880")
        self.minsize(1120, 720)
        self.configure(bg=COLORS["panel"])

        self.lab_module = None
        self.last_result: dict | None = None
        self.last_waypoints: np.ndarray | None = None
        self.metric_labels: dict[str, tk.Label] = {}
        self.parameter_vars: dict[str, tk.StringVar] = {}

        self._configure_styles()
        self._build_header()
        self._build_workspace()
        self._build_status_bar()
        self._bind_shortcuts()

        self.load_preset("Demonstration mission")
        self.after(100, self.reload_lab_module)

    def _configure_styles(self) -> None:
        style = ttk.Style(self)
        if "clam" in style.theme_names():
            style.theme_use("clam")

        style.configure("App.TFrame", background=COLORS["panel"])
        style.configure("Card.TFrame", background=COLORS["white"])
        style.configure(
            "TLabel",
            background=COLORS["panel"],
            foreground=COLORS["ink"],
            font=("TkDefaultFont", 10),
        )
        style.configure(
            "Card.TLabel",
            background=COLORS["white"],
            foreground=COLORS["ink"],
        )
        style.configure(
            "Section.TLabel",
            background=COLORS["panel"],
            foreground=COLORS["navy"],
            font=("TkDefaultFont", 11, "bold"),
        )
        style.configure(
            "TNotebook",
            background=COLORS["panel"],
            borderwidth=0,
            tabmargins=(4, 5, 4, 0),
        )
        style.configure(
            "TNotebook.Tab",
            padding=(16, 8),
            foreground=COLORS["muted"],
            background="#E4EDF3",
            font=("TkDefaultFont", 10, "bold"),
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", COLORS["white"])],
            foreground=[("selected", COLORS["navy"])],
        )
        style.configure(
            "Accent.TButton",
            background=COLORS["blue"],
            foreground=COLORS["white"],
            borderwidth=0,
            padding=(14, 9),
            font=("TkDefaultFont", 10, "bold"),
        )
        style.map(
            "Accent.TButton",
            background=[("active", COLORS["navy"]), ("disabled", "#AABBC7")],
            foreground=[("disabled", "#EEF2F4")],
        )
        style.configure(
            "Secondary.TButton",
            background="#E4EDF3",
            foreground=COLORS["navy"],
            borderwidth=0,
            padding=(10, 7),
        )
        style.map("Secondary.TButton", background=[("active", "#D2E2EC")])
        style.configure(
            "Danger.TButton",
            background="#F7E3E3",
            foreground=COLORS["red"],
            borderwidth=0,
            padding=(10, 7),
        )
        style.map("Danger.TButton", background=[("active", "#F0CCCC")])
        style.configure(
            "Treeview",
            background=COLORS["white"],
            fieldbackground=COLORS["white"],
            foreground=COLORS["ink"],
            rowheight=28,
            borderwidth=0,
        )
        style.configure(
            "Treeview.Heading",
            background="#E7F0F5",
            foreground=COLORS["navy"],
            relief="flat",
            font=("TkDefaultFont", 9, "bold"),
        )
        style.map("Treeview", background=[("selected", "#CDE8F5")], foreground=[("selected", COLORS["ink"])])
        style.configure(
            "TLabelframe",
            background=COLORS["panel"],
            bordercolor=COLORS["line"],
            relief="solid",
            borderwidth=1,
        )
        style.configure(
            "TLabelframe.Label",
            background=COLORS["panel"],
            foreground=COLORS["navy"],
            font=("TkDefaultFont", 10, "bold"),
        )
        style.configure("TEntry", padding=6, fieldbackground=COLORS["white"])
        style.configure("TCombobox", padding=5)

    def _build_header(self) -> None:
        header = tk.Frame(self, bg=COLORS["navy"], height=76)
        header.pack(fill="x")
        header.pack_propagate(False)

        title_block = tk.Frame(header, bg=COLORS["navy"])
        title_block.pack(side="left", padx=24, pady=12)
        tk.Label(
            title_block,
            text="DRONE DELIVERY SIMULATOR",
            bg=COLORS["navy"],
            fg=COLORS["white"],
            font=("TkDefaultFont", 17, "bold"),
        ).pack(anchor="w")
        tk.Label(
            title_block,
            text="Interactive companion for decomposition and abstraction",
            bg=COLORS["navy"],
            fg="#C7DFEE",
            font=("TkDefaultFont", 10),
        ).pack(anchor="w", pady=(2, 0))

        self.module_badge = tk.Label(
            header,
            text="LAB05.PY NOT LOADED",
            bg="#4A5D73",
            fg=COLORS["white"],
            padx=12,
            pady=7,
            font=("TkDefaultFont", 9, "bold"),
        )
        self.module_badge.pack(side="right", padx=24)

    def _build_workspace(self) -> None:
        outer = ttk.Frame(self, style="App.TFrame", padding=(16, 14, 16, 8))
        outer.pack(fill="both", expand=True)

        panes = ttk.Panedwindow(outer, orient="horizontal")
        panes.pack(fill="both", expand=True)

        controls = ttk.Frame(panes, style="App.TFrame", width=405)
        output = ttk.Frame(panes, style="App.TFrame")
        panes.add(controls, weight=0)
        panes.add(output, weight=1)

        self._build_controls(controls)
        self._build_output(output)

    def _build_controls(self, parent: ttk.Frame) -> None:
        notebook = ttk.Notebook(parent)
        notebook.pack(fill="both", expand=True, padx=(0, 12))

        mission_scroll = ScrollableFrame(notebook)
        model_scroll = ScrollableFrame(notebook)
        notebook.add(mission_scroll, text="Mission")
        notebook.add(model_scroll, text="Model")

        mission_tab = ttk.Frame(mission_scroll.content, style="App.TFrame", padding=12)
        model_tab = ttk.Frame(model_scroll.content, style="App.TFrame", padding=12)
        mission_tab.pack(fill="both", expand=True)
        model_tab.pack(fill="both", expand=True)

        ttk.Label(mission_tab, text="Scenario", style="Section.TLabel").pack(anchor="w")
        preset_row = ttk.Frame(mission_tab, style="App.TFrame")
        preset_row.pack(fill="x", pady=(6, 12))
        self.preset_var = tk.StringVar(value="Demonstration mission")
        preset_box = ttk.Combobox(
            preset_row,
            textvariable=self.preset_var,
            values=list(PRESETS),
            state="readonly",
        )
        preset_box.pack(side="left", fill="x", expand=True)
        ttk.Button(
            preset_row,
            text="Load",
            style="Secondary.TButton",
            command=lambda: self.load_preset(self.preset_var.get()),
        ).pack(side="left", padx=(8, 0))

        ttk.Label(mission_tab, text="Ordered waypoints (m)", style="Section.TLabel").pack(anchor="w")
        route_frame = ttk.Frame(mission_tab, style="Card.TFrame")
        route_frame.pack(fill="both", expand=True, pady=(6, 8))
        self.waypoint_tree = ttk.Treeview(
            route_frame,
            columns=("index", "east", "north"),
            show="headings",
            height=8,
            selectmode="browse",
        )
        self.waypoint_tree.heading("index", text="#")
        self.waypoint_tree.heading("east", text="East, x")
        self.waypoint_tree.heading("north", text="North, y")
        self.waypoint_tree.column("index", width=38, anchor="center", stretch=False)
        self.waypoint_tree.column("east", width=115, anchor="e")
        self.waypoint_tree.column("north", width=115, anchor="e")
        route_scroll = ttk.Scrollbar(route_frame, orient="vertical", command=self.waypoint_tree.yview)
        self.waypoint_tree.configure(yscrollcommand=route_scroll.set)
        self.waypoint_tree.pack(side="left", fill="both", expand=True)
        route_scroll.pack(side="right", fill="y")
        self.waypoint_tree.bind("<<TreeviewSelect>>", self._fill_waypoint_editor)

        editor = ttk.Frame(mission_tab, style="App.TFrame")
        editor.pack(fill="x", pady=(2, 6))
        self.east_var = tk.StringVar()
        self.north_var = tk.StringVar()
        ttk.Label(editor, text="x").grid(row=0, column=0, padx=(0, 4))
        ttk.Entry(editor, textvariable=self.east_var, width=10).grid(row=0, column=1, sticky="ew")
        ttk.Label(editor, text="y").grid(row=0, column=2, padx=(8, 4))
        ttk.Entry(editor, textvariable=self.north_var, width=10).grid(row=0, column=3, sticky="ew")
        editor.columnconfigure(1, weight=1)
        editor.columnconfigure(3, weight=1)

        route_buttons = ttk.Frame(mission_tab, style="App.TFrame")
        route_buttons.pack(fill="x", pady=(0, 12))
        ttk.Button(route_buttons, text="Add", style="Secondary.TButton", command=self._add_waypoint).pack(side="left")
        ttk.Button(route_buttons, text="Update", style="Secondary.TButton", command=self._update_waypoint).pack(side="left", padx=5)
        ttk.Button(route_buttons, text="Up", style="Secondary.TButton", command=lambda: self._move_waypoint(-1)).pack(side="left")
        ttk.Button(route_buttons, text="Down", style="Secondary.TButton", command=lambda: self._move_waypoint(1)).pack(side="left", padx=5)
        ttk.Button(route_buttons, text="Remove", style="Danger.TButton", command=self._remove_waypoint).pack(side="right")

        parameters = ttk.LabelFrame(mission_tab, text="Mission and weather", padding=10)
        parameters.pack(fill="x")
        self._add_parameter_grid(
            parameters,
            [
                ("airspeed", "Airspeed", "m/s"),
                ("wind_x", "Wind east", "m/s"),
                ("wind_y", "Wind north", "m/s"),
                ("payload", "Payload", "kg"),
                ("capacity", "Battery capacity", "Wh"),
                ("initial", "Initial charge", "%"),
                ("reserve", "Reserve charge", "%"),
            ],
        )

        action_row = ttk.Frame(mission_tab, style="App.TFrame")
        action_row.pack(fill="x", pady=(14, 0))
        self.simulate_button = ttk.Button(
            action_row,
            text="Simulate delivery",
            style="Accent.TButton",
            command=self.simulate,
        )
        self.simulate_button.pack(side="left", fill="x", expand=True)
        self.export_button = ttk.Button(
            action_row,
            text="Export CSV",
            style="Secondary.TButton",
            command=self.export_csv,
            state="disabled",
        )
        self.export_button.pack(side="left", padx=(8, 0))

        ttk.Label(model_tab, text="Replaceable power abstraction", style="Section.TLabel").pack(anchor="w")
        ttk.Label(
            model_tab,
            text=(
                "These coefficients are passed directly to the public "
                "simulate_delivery interface. Change them to explore sensitivity."
            ),
            wraplength=340,
            justify="left",
        ).pack(anchor="w", pady=(5, 12))

        power_frame = ttk.LabelFrame(model_tab, text="Power-law parameters", padding=12)
        power_frame.pack(fill="x")
        self._add_parameter_grid(
            power_frame,
            [
                ("p_hover", "Hover power", "W"),
                ("c_drag", "Drag coefficient", "model units"),
                ("c_payload", "Payload coefficient", "W/kg"),
            ],
        )

        assumptions = ttk.LabelFrame(model_tab, text="Current abstraction", padding=12)
        assumptions.pack(fill="x", pady=(14, 0))
        assumption_text = (
            "• Two-dimensional waypoint route\n"
            "• Constant commanded airspeed\n"
            "• Steady, spatially uniform wind\n"
            "• Lumped algebraic power law\n"
            "• Ideal energy-based battery charge"
        )
        ttk.Label(assumptions, text=assumption_text, justify="left").pack(anchor="w")

        contract = ttk.LabelFrame(model_tab, text="Software boundary", padding=12)
        contract.pack(fill="x", pady=(14, 0))
        ttk.Label(
            contract,
            text=(
                "The app supplies arrays and SI-valued scalars, then consumes only "
                "the documented result dictionary. Physics remains in lab05.py."
            ),
            wraplength=340,
            justify="left",
        ).pack(anchor="w")
        ttk.Button(
            contract,
            text="Reload lab05.py",
            style="Secondary.TButton",
            command=self.reload_lab_module,
        ).pack(anchor="w", pady=(10, 0))

    def _add_parameter_grid(self, parent: ttk.Frame, specifications: list[tuple[str, str, str]]) -> None:
        for row, (key, label, unit) in enumerate(specifications):
            variable = self.parameter_vars.setdefault(key, tk.StringVar())
            ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=3)
            ttk.Entry(parent, textvariable=variable, width=13).grid(
                row=row, column=1, sticky="ew", padx=(10, 8), pady=3
            )
            ttk.Label(parent, text=unit, foreground=COLORS["muted"]).grid(
                row=row, column=2, sticky="w", pady=3
            )
        parent.columnconfigure(1, weight=1)

    def _build_output(self, parent: ttk.Frame) -> None:
        metrics = ttk.Frame(parent, style="App.TFrame")
        metrics.pack(fill="x", pady=(0, 12))
        metric_specs = [
            ("decision", "MISSION", "Not simulated"),
            ("distance", "DISTANCE", "—"),
            ("time", "FLIGHT TIME", "—"),
            ("energy", "ENERGY", "—"),
            ("charge", "FINAL CHARGE", "—"),
            ("capacity", "MIN. CAPACITY", "—"),
        ]
        for column, (key, heading, value) in enumerate(metric_specs):
            card = tk.Frame(
                metrics,
                bg=COLORS["white"],
                highlightbackground=COLORS["line"],
                highlightthickness=1,
                padx=12,
                pady=10,
            )
            card.grid(row=0, column=column, sticky="nsew", padx=(0 if column == 0 else 5, 0))
            tk.Label(
                card,
                text=heading,
                bg=COLORS["white"],
                fg=COLORS["muted"],
                font=("TkDefaultFont", 8, "bold"),
            ).pack(anchor="w")
            value_label = tk.Label(
                card,
                text=value,
                bg=COLORS["white"],
                fg=COLORS["navy"],
                font=("TkDefaultFont", 12, "bold"),
            )
            value_label.pack(anchor="w", pady=(5, 0))
            self.metric_labels[key] = value_label
            metrics.columnconfigure(column, weight=1, uniform="metric")

        self.output_notebook = ttk.Notebook(parent)
        self.output_notebook.pack(fill="both", expand=True)
        dashboard_tab = ttk.Frame(self.output_notebook, style="Card.TFrame")
        segments_tab = ttk.Frame(self.output_notebook, style="Card.TFrame", padding=12)
        diagnostics_tab = ttk.Frame(self.output_notebook, style="Card.TFrame", padding=12)
        self.output_notebook.add(dashboard_tab, text="Dashboard")
        self.output_notebook.add(segments_tab, text="Segment data")
        self.output_notebook.add(diagnostics_tab, text="Diagnostics")

        self.figure = Figure(figsize=(10.5, 5.7), dpi=100, facecolor=COLORS["white"])
        self.axes = self.figure.subplots(1, 3)
        self.figure.subplots_adjust(left=0.075, right=0.975, bottom=0.16, top=0.88, wspace=0.36)
        self._draw_empty_dashboard()

        self.canvas = FigureCanvasTkAgg(self.figure, master=dashboard_tab)
        toolbar_frame = ttk.Frame(dashboard_tab, style="Card.TFrame")
        toolbar_frame.pack(side="bottom", fill="x")
        self.toolbar = NavigationToolbar2Tk(self.canvas, toolbar_frame, pack_toolbar=False)
        self.toolbar.update()
        self.toolbar.pack(side="left", fill="x")
        self.canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
        self.canvas.draw()

        columns = ("segment", "distance", "speed", "time", "energy", "charge")
        self.segment_tree = ttk.Treeview(segments_tab, columns=columns, show="headings")
        headings = {
            "segment": "Segment",
            "distance": "Distance (m)",
            "speed": "Ground speed (m/s)",
            "time": "Time (s)",
            "energy": "Energy (Wh)",
            "charge": "Charge after (%)",
        }
        widths = {"segment": 75, "distance": 130, "speed": 150, "time": 110, "energy": 120, "charge": 145}
        for name in columns:
            self.segment_tree.heading(name, text=headings[name])
            self.segment_tree.column(name, width=widths[name], anchor="center")
        segment_scroll = ttk.Scrollbar(segments_tab, orient="vertical", command=self.segment_tree.yview)
        self.segment_tree.configure(yscrollcommand=segment_scroll.set)
        self.segment_tree.pack(side="left", fill="both", expand=True)
        segment_scroll.pack(side="right", fill="y")

        self.diagnostics_text = tk.Text(
            diagnostics_tab,
            wrap="word",
            bg=COLORS["white"],
            fg=COLORS["ink"],
            insertbackground=COLORS["ink"],
            relief="flat",
            padx=12,
            pady=12,
            font=("TkFixedFont", 10),
        )
        diagnostics_scroll = ttk.Scrollbar(
            diagnostics_tab, orient="vertical", command=self.diagnostics_text.yview
        )
        self.diagnostics_text.configure(yscrollcommand=diagnostics_scroll.set)
        self.diagnostics_text.pack(side="left", fill="both", expand=True)
        diagnostics_scroll.pack(side="right", fill="y")
        self._set_diagnostics(
            "Ready. The app will import lab05.py from this folder and call "
            "simulate_delivery using the mission inputs."
        )

    def _build_status_bar(self) -> None:
        bar = tk.Frame(self, bg="#DCE7EE", height=28)
        bar.pack(fill="x", side="bottom")
        bar.pack_propagate(False)
        self.status_var = tk.StringVar(value="Ready")
        tk.Label(
            bar,
            textvariable=self.status_var,
            bg="#DCE7EE",
            fg=COLORS["muted"],
            anchor="w",
            padx=16,
            font=("TkDefaultFont", 9),
        ).pack(fill="both", expand=True)

    def _bind_shortcuts(self) -> None:
        self.bind("<Control-Return>", lambda _event: self.simulate())
        self.bind("<Control-r>", lambda _event: self.reload_lab_module())
        self.bind("<Control-s>", lambda _event: self.export_csv())

    def load_preset(self, name: str) -> None:
        preset = PRESETS.get(name)
        if preset is None:
            return
        self._set_waypoints(preset["waypoints"])
        for key, value in preset.items():
            if key != "waypoints":
                self.parameter_vars[key].set(str(value))
        self.status_var.set(f"Loaded preset: {name}")

    def _set_waypoints(self, points) -> None:
        self.waypoint_tree.delete(*self.waypoint_tree.get_children())
        for index, (east, north) in enumerate(points):
            self.waypoint_tree.insert("", "end", values=(index, f"{east:g}", f"{north:g}"))
        self._renumber_waypoints()

    def _renumber_waypoints(self) -> None:
        for index, item in enumerate(self.waypoint_tree.get_children()):
            values = list(self.waypoint_tree.item(item, "values"))
            values[0] = index
            self.waypoint_tree.item(item, values=values)

    def _read_waypoint_editor(self) -> tuple[float, float]:
        try:
            east = float(self.east_var.get())
            north = float(self.north_var.get())
        except ValueError as exc:
            raise ValueError("Waypoint x and y must be numbers.") from exc
        if not np.isfinite(east) or not np.isfinite(north):
            raise ValueError("Waypoint coordinates must be finite.")
        return east, north

    def _add_waypoint(self) -> None:
        try:
            east, north = self._read_waypoint_editor()
        except ValueError as exc:
            messagebox.showerror("Invalid waypoint", str(exc), parent=self)
            return
        self.waypoint_tree.insert("", "end", values=(0, f"{east:g}", f"{north:g}"))
        self._renumber_waypoints()
        self.east_var.set("")
        self.north_var.set("")

    def _update_waypoint(self) -> None:
        selection = self.waypoint_tree.selection()
        if not selection:
            messagebox.showinfo("Select a waypoint", "Select a waypoint to update.", parent=self)
            return
        try:
            east, north = self._read_waypoint_editor()
        except ValueError as exc:
            messagebox.showerror("Invalid waypoint", str(exc), parent=self)
            return
        item = selection[0]
        index = self.waypoint_tree.item(item, "values")[0]
        self.waypoint_tree.item(item, values=(index, f"{east:g}", f"{north:g}"))

    def _remove_waypoint(self) -> None:
        selection = self.waypoint_tree.selection()
        if selection:
            self.waypoint_tree.delete(selection[0])
            self._renumber_waypoints()

    def _move_waypoint(self, offset: int) -> None:
        selection = self.waypoint_tree.selection()
        if not selection:
            return
        item = selection[0]
        children = list(self.waypoint_tree.get_children())
        old_index = children.index(item)
        new_index = old_index + offset
        if 0 <= new_index < len(children):
            self.waypoint_tree.move(item, "", new_index)
            self._renumber_waypoints()
            self.waypoint_tree.selection_set(item)

    def _fill_waypoint_editor(self, _event=None) -> None:
        selection = self.waypoint_tree.selection()
        if selection:
            _, east, north = self.waypoint_tree.item(selection[0], "values")
            self.east_var.set(east)
            self.north_var.set(north)

    def _collect_inputs(self) -> tuple[np.ndarray, dict[str, float]]:
        rows = [self.waypoint_tree.item(item, "values") for item in self.waypoint_tree.get_children()]
        if len(rows) < 2:
            raise ValueError("Enter at least two waypoints.")
        waypoints = np.asarray([[float(row[1]), float(row[2])] for row in rows], dtype=float)

        values: dict[str, float] = {}
        labels = {
            "airspeed": "Airspeed",
            "wind_x": "Wind east",
            "wind_y": "Wind north",
            "payload": "Payload",
            "capacity": "Battery capacity",
            "initial": "Initial charge",
            "reserve": "Reserve charge",
            "p_hover": "Hover power",
            "c_drag": "Drag coefficient",
            "c_payload": "Payload coefficient",
        }
        for key, label in labels.items():
            try:
                value = float(self.parameter_vars[key].get())
            except ValueError as exc:
                raise ValueError(f"{label} must be a number.") from exc
            if not np.isfinite(value):
                raise ValueError(f"{label} must be finite.")
            values[key] = value
        return waypoints, values

    def reload_lab_module(self) -> None:
        app_directory = Path(__file__).resolve().parent
        lab_path = app_directory / LAB_FILENAME
        if not lab_path.is_file():
            self.lab_module = None
            self.module_badge.configure(text="LAB05.PY MISSING", bg=COLORS["red"])
            self.status_var.set(f"Place {LAB_FILENAME} beside this app, then reload.")
            self._set_diagnostics(
                f"Could not find {lab_path}\n\n"
                f"Save the your file as {LAB_FILENAME} in the same folder as this app."
            )
            return

        directory_text = str(app_directory)
        if directory_text not in sys.path:
            sys.path.insert(0, directory_text)
        importlib.invalidate_caches()

        try:
            sys.modules.pop("lab05", None)
            module = importlib.import_module("lab05")
            imported_path = Path(module.__file__).resolve()
            if imported_path != lab_path.resolve():
                raise ImportError(f"Imported {imported_path}, expected {lab_path.resolve()}")
            if not callable(getattr(module, "simulate_delivery", None)):
                raise AttributeError("lab05.py does not define a callable simulate_delivery function")
            self.lab_module = module
        except Exception:
            self.lab_module = None
            self.module_badge.configure(text="LAB05.PY ERROR", bg=COLORS["red"])
            self.status_var.set("lab05.py could not be imported. See Diagnostics.")
            self._set_diagnostics("IMPORT ERROR\n\n" + traceback.format_exc())
            self.output_notebook.select(2)
            return

        self.module_badge.configure(text="LAB05.PY LOADED", bg=COLORS["green"])
        self.status_var.set("Loaded lab05.py successfully. Ready to simulate.")
        self._set_diagnostics(
            f"Loaded: {lab_path}\n\n"
            "Interface found: simulate_delivery(...)\n"
            "Edit lab05.py, save it, then use Reload lab05.py or Ctrl+R."
        )

    def simulate(self) -> None:
        if self.lab_module is None:
            self.reload_lab_module()
            if self.lab_module is None:
                messagebox.showerror(
                    "lab05.py unavailable",
                    "The accompanying module could not be loaded. Open the Diagnostics tab for details.",
                    parent=self,
                )
                return

        try:
            waypoints, values = self._collect_inputs()
            result = self.lab_module.simulate_delivery(
                waypoints,
                airspeed=values["airspeed"],
                wind=np.array([values["wind_x"], values["wind_y"]]),
                payload_mass=values["payload"],
                battery_capacity_wh=values["capacity"],
                initial_charge=values["initial"],
                reserve_charge=values["reserve"],
                p_hover=values["p_hover"],
                c_drag=values["c_drag"],
                c_payload=values["c_payload"],
            )
            self._validate_result(result, len(waypoints) - 1)
        except Exception as exc:
            self.last_result = None
            self.export_button.configure(state="disabled")
            self.status_var.set("Simulation failed. See Diagnostics.")
            self._set_diagnostics("SIMULATION ERROR\n\n" + traceback.format_exc())
            self.output_notebook.select(2)
            messagebox.showerror(
                "Simulation failed",
                f"{type(exc).__name__}: {exc}\n\nFull details are in the Diagnostics tab.",
                parent=self,
            )
            return

        self.last_result = result
        self.last_waypoints = waypoints.copy()
        self._update_metrics(result)
        self._update_dashboard(waypoints, result)
        self._update_segment_table(result)
        self._set_diagnostics(self._format_diagnostics(waypoints, values, result))
        self.output_notebook.select(0)
        self.export_button.configure(state="normal")
        verdict = "feasible" if bool(result["can_complete"]) else "not feasible"
        self.status_var.set(f"Simulation complete: mission is {verdict} under the current abstraction.")

    def _validate_result(self, result, segment_count: int) -> None:
        if not isinstance(result, dict):
            raise TypeError("simulate_delivery must return a dictionary")
        missing = self.REQUIRED_RESULT_KEYS.difference(result)
        if missing:
            raise KeyError("Result is missing keys: " + ", ".join(sorted(missing)))
        segment_keys = ("distances", "ground_speeds", "times", "segment_energy_wh")
        waypoint_keys = ("cumulative_time", "cumulative_energy_wh", "charge_percent")
        for key in segment_keys:
            if np.asarray(result[key]).shape != (segment_count,):
                raise ValueError(f"result['{key}'] must have shape ({segment_count},)")
        for key in waypoint_keys:
            if np.asarray(result[key]).shape != (segment_count + 1,):
                raise ValueError(f"result['{key}'] must have shape ({segment_count + 1},)")

    def _update_metrics(self, result: dict) -> None:
        feasible = bool(result["can_complete"])
        decision_label = self.metric_labels["decision"]
        decision_label.configure(
            text="FEASIBLE" if feasible else "NO-GO",
            fg=COLORS["green"] if feasible else COLORS["red"],
        )
        self.metric_labels["distance"].configure(text=f"{float(result['total_distance']) / 1000:.2f} km")
        self.metric_labels["time"].configure(text=f"{float(result['total_time']) / 60:.2f} min")
        self.metric_labels["energy"].configure(text=f"{float(result['total_energy_wh']):.2f} Wh")
        self.metric_labels["charge"].configure(text=f"{float(result['final_charge']):.1f}%")
        self.metric_labels["capacity"].configure(text=f"{float(result['minimum_capacity_wh']):.1f} Wh")

    def _draw_empty_dashboard(self) -> None:
        titles = ("Delivery route", "Battery reserve", "Segment ground speeds")
        for axis, title in zip(self.axes, titles):
            axis.clear()
            axis.set_title(title, color=COLORS["navy"], fontweight="bold", pad=12)
            axis.text(
                0.5,
                0.5,
                "Run a simulation",
                transform=axis.transAxes,
                ha="center",
                va="center",
                color=COLORS["muted"],
            )
            axis.set_xticks([])
            axis.set_yticks([])

    def _style_axis(self, axis) -> None:
        axis.grid(True, color="#DDE7ED", linewidth=0.8, alpha=0.9)
        axis.set_axisbelow(True)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.spines["left"].set_color("#9FB2BF")
        axis.spines["bottom"].set_color("#9FB2BF")
        axis.tick_params(colors=COLORS["muted"], labelsize=8)
        axis.xaxis.label.set_color(COLORS["ink"])
        axis.yaxis.label.set_color(COLORS["ink"])

    def _update_dashboard(self, waypoints: np.ndarray, result: dict) -> None:
        for axis in self.axes:
            axis.clear()

        route_axis, charge_axis, speed_axis = self.axes
        route_axis.plot(
            waypoints[:, 0],
            waypoints[:, 1],
            "o-",
            color=COLORS["blue"],
            linewidth=2.2,
            markersize=6,
        )
        for index, (east, north) in enumerate(waypoints):
            route_axis.annotate(
                str(index),
                (east, north),
                xytext=(5, 5),
                textcoords="offset points",
                color=COLORS["navy"],
                fontsize=8,
                fontweight="bold",
            )
        route_axis.set_aspect("equal", adjustable="datalim")
        route_axis.set_xlabel("east coordinate (m)")
        route_axis.set_ylabel("north coordinate (m)")
        route_axis.set_title("Delivery route", color=COLORS["navy"], fontweight="bold", pad=12)
        self._style_axis(route_axis)

        minutes = np.asarray(result["cumulative_time"], dtype=float) / 60.0
        charge = np.asarray(result["charge_percent"], dtype=float)
        reserve = float(result["reserve_charge"])
        charge_axis.plot(
            minutes,
            charge,
            "o-",
            color=COLORS["teal"],
            linewidth=2.2,
            markersize=5,
            label="charge",
        )
        charge_axis.axhline(
            reserve,
            color=COLORS["orange"],
            linestyle="--",
            linewidth=1.8,
            label="reserve",
        )
        charge_axis.fill_between(
            minutes,
            reserve,
            charge,
            where=charge >= reserve,
            color=COLORS["green"],
            alpha=0.10,
        )
        charge_axis.set_xlabel("elapsed time (min)")
        charge_axis.set_ylabel("charge (%)")
        charge_axis.set_title("Battery reserve", color=COLORS["navy"], fontweight="bold", pad=12)
        charge_axis.legend(frameon=False, fontsize=8)
        self._style_axis(charge_axis)

        speeds = np.asarray(result["ground_speeds"], dtype=float)
        segments = np.arange(1, len(speeds) + 1)
        speed_axis.bar(segments, speeds, color=COLORS["cyan"], edgecolor=COLORS["teal"], linewidth=0.8)
        speed_axis.set_xticks(segments)
        speed_axis.set_xlabel("segment")
        speed_axis.set_ylabel("ground speed (m/s)")
        speed_axis.set_title(
            "Segment ground speeds", color=COLORS["navy"], fontweight="bold", pad=12
        )
        self._style_axis(speed_axis)

        self.figure.canvas.draw_idle()

    def _update_segment_table(self, result: dict) -> None:
        self.segment_tree.delete(*self.segment_tree.get_children())
        arrays = {
            key: np.asarray(result[key], dtype=float)
            for key in ("distances", "ground_speeds", "times", "segment_energy_wh", "charge_percent")
        }
        for index in range(len(arrays["distances"])):
            self.segment_tree.insert(
                "",
                "end",
                values=(
                    index + 1,
                    f"{arrays['distances'][index]:.2f}",
                    f"{arrays['ground_speeds'][index]:.3f}",
                    f"{arrays['times'][index]:.2f}",
                    f"{arrays['segment_energy_wh'][index]:.3f}",
                    f"{arrays['charge_percent'][index + 1]:.2f}",
                ),
            )

    def _format_diagnostics(self, waypoints: np.ndarray, values: dict, result: dict) -> str:
        verdict = "FEASIBLE" if bool(result["can_complete"]) else "NOT FEASIBLE"
        margin = float(result["final_charge"]) - float(result["reserve_charge"])
        lines = [
            "SIMULATION COMPLETED",
            "=" * 72,
            f"Decision: {verdict}",
            f"Reserve margin: {margin:+.3f} percentage points",
            "",
            "INPUT CONTRACT",
            f"  Waypoints: {len(waypoints)} ({len(waypoints) - 1} segments)",
            f"  Airspeed: {values['airspeed']:.3f} m/s",
            f"  Wind: ({values['wind_x']:.3f}, {values['wind_y']:.3f}) m/s",
            f"  Payload: {values['payload']:.3f} kg",
            f"  Battery: {values['capacity']:.3f} Wh at {values['initial']:.3f}%",
            f"  Required reserve: {values['reserve']:.3f}%",
            "",
            "OUTPUT EVIDENCE",
            f"  Total distance: {float(result['total_distance']):.3f} m",
            f"  Total flight time: {float(result['total_time']):.3f} s",
            f"  Total energy: {float(result['total_energy_wh']):.6f} Wh",
            f"  Final charge: {float(result['final_charge']):.6f}%",
            f"  Minimum ideal capacity: {float(result['minimum_capacity_wh']):.6f} Wh",
            "",
            "INTERFACE CHECKS",
            f"  Result keys present: {len(self.REQUIRED_RESULT_KEYS)} / {len(self.REQUIRED_RESULT_KEYS)}",
            f"  Segment array length: {len(result['distances'])}",
            f"  Waypoint-history length: {len(result['charge_percent'])}",
            "",
            "Interpret this result only within the model assumptions shown on the Model tab.",
        ]
        return "\n".join(lines)

    def _set_diagnostics(self, text: str) -> None:
        self.diagnostics_text.configure(state="normal")
        self.diagnostics_text.delete("1.0", "end")
        self.diagnostics_text.insert("1.0", text)
        self.diagnostics_text.configure(state="disabled")

    def export_csv(self) -> None:
        if self.last_result is None or self.last_waypoints is None:
            return
        path = filedialog.asksaveasfilename(
            parent=self,
            title="Export simulation data",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
            initialfile="drone_delivery_results.csv",
        )
        if not path:
            return

        result = self.last_result
        try:
            with open(path, "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["Drone delivery simulation"])
                writer.writerow(["can_complete", bool(result["can_complete"])])
                writer.writerow(["total_distance_m", float(result["total_distance"])])
                writer.writerow(["total_time_s", float(result["total_time"])])
                writer.writerow(["total_energy_wh", float(result["total_energy_wh"])])
                writer.writerow(["final_charge_percent", float(result["final_charge"])])
                writer.writerow(["reserve_charge_percent", float(result["reserve_charge"])])
                writer.writerow(["minimum_capacity_wh", float(result["minimum_capacity_wh"])])
                writer.writerow([])
                writer.writerow(
                    [
                        "segment",
                        "start_x_m",
                        "start_y_m",
                        "end_x_m",
                        "end_y_m",
                        "distance_m",
                        "ground_speed_m_per_s",
                        "time_s",
                        "energy_wh",
                        "cumulative_time_s",
                        "charge_after_percent",
                    ]
                )
                for index in range(len(result["distances"])):
                    writer.writerow(
                        [
                            index + 1,
                            self.last_waypoints[index, 0],
                            self.last_waypoints[index, 1],
                            self.last_waypoints[index + 1, 0],
                            self.last_waypoints[index + 1, 1],
                            result["distances"][index],
                            result["ground_speeds"][index],
                            result["times"][index],
                            result["segment_energy_wh"][index],
                            result["cumulative_time"][index + 1],
                            result["charge_percent"][index + 1],
                        ]
                    )
        except OSError as exc:
            messagebox.showerror("Export failed", str(exc), parent=self)
            return
        self.status_var.set(f"Exported simulation data to {path}")


def main() -> None:
    app = DroneDeliveryApp()
    app.mainloop()


if __name__ == "__main__":
    main()
