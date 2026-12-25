#!/usr/bin/env python3
"""Add a configurable linear/radial gradient tool to the pinned Paintroid source."""
from pathlib import Path
import sys

root = Path(sys.argv[1] if len(sys.argv) > 1 else "external/Paintroid")
base = root / "Paintroid/src/main/java/org/catrobat/paintroid"

def edit(path: Path, old: str, new: str, count: int = 1) -> None:
    source = path.read_text(encoding="utf-8")
    found = source.count(old)
    if found != count:
        raise SystemExit(f"{path}: expected {count} occurrence(s), found {found}: {old[:100]!r}")
    path.write_text(source.replace(old, new, count), encoding="utf-8")

tool = """package org.catrobat.paintroid.tools.implementation

import android.graphics.Canvas
import android.graphics.Color
import android.graphics.LinearGradient
import android.graphics.RadialGradient
import android.graphics.Paint
import android.graphics.PointF
import android.graphics.Shader
import androidx.test.espresso.idling.CountingIdlingResource
import org.catrobat.paintroid.command.CommandManager
import org.catrobat.paintroid.command.implementation.GradientCommand
import org.catrobat.paintroid.tools.ContextCallback
import org.catrobat.paintroid.tools.ToolPaint
import org.catrobat.paintroid.tools.ToolType
import org.catrobat.paintroid.tools.Workspace
import org.catrobat.paintroid.tools.options.ToolOptionsViewController
import org.catrobat.paintroid.tools.options.GradientToolOptionsView
import kotlin.math.hypot

/** Interactive gradient tool with persistent command settings. */
class GradientTool(
    optionsView: GradientToolOptionsView,
    contextCallback: ContextCallback,
    toolOptionsViewController: ToolOptionsViewController,
    toolPaint: ToolPaint,
    workspace: Workspace,
    idlingResource: CountingIdlingResource,
    commandManager: CommandManager,
    override var drawTime: Long
) : BaseTool(
    contextCallback, toolOptionsViewController, toolPaint, workspace, idlingResource, commandManager
), GradientToolOptionsView.Callback {
    override val toolType: ToolType = ToolType.GRADIENT
    private var startPoint: PointF? = null
    private var endPoint: PointF? = null
    private var startColor = toolPaint.color
    private var endColor = Color.WHITE
    private var opacity = 255
    private var radial = false

    init {
        optionsView.setCallback(this)
    }

    override fun onGradientSettingsChanged(startColor: Int, endColor: Int, opacity: Int, radial: Boolean) {
        this.startColor = startColor
        this.endColor = endColor
        this.opacity = opacity.coerceIn(0, 255)
        this.radial = radial
        workspace.invalidate()
    }

    override fun handleDown(coordinate: PointF?): Boolean {
        coordinate ?: return false
        if (!workspace.contains(coordinate)) return false
        super.handleDown(coordinate)
        startPoint = PointF(coordinate.x, coordinate.y)
        endPoint = PointF(coordinate.x, coordinate.y)
        workspace.invalidate()
        return true
    }

    override fun handleMove(coordinate: PointF?, shouldAnimate: Boolean): Boolean {
        coordinate ?: return false
        if (startPoint == null) return false
        super.handleMove(coordinate, shouldAnimate)
        endPoint = PointF(coordinate.x, coordinate.y)
        workspace.invalidate()
        return true
    }

    override fun handleUp(coordinate: PointF?): Boolean {
        val start = startPoint ?: return false
        val end = coordinate ?: endPoint ?: return false
        endPoint = PointF(end.x, end.y)
        if (workspace.contains(end) &&
            hypot((end.x - start.x).toDouble(), (end.y - start.y).toDouble()) >= 1.0
        ) {
            commandManager.addCommand(
                GradientCommand(start.x, start.y, end.x, end.y, startColor, endColor, opacity, radial)
            )
        }
        resetInternalState()
        super.handleUp(coordinate)
        return true
    }

    private fun createShader(start: PointF, end: PointF): Shader {
        return if (radial) {
            val radius = hypot((end.x - start.x).toDouble(), (end.y - start.y).toDouble())
                .toFloat().coerceAtLeast(1f)
            RadialGradient(start.x, start.y, radius, startColor, endColor, Shader.TileMode.CLAMP)
        } else {
            val dx = end.x - start.x
            val dy = end.y - start.y
            val isZeroLength = hypot(dx.toDouble(), dy.toDouble()) < 1.0
            val safeEndX = if (isZeroLength) start.x + 1f else end.x
            val safeEndY = if (isZeroLength) start.y else end.y
            LinearGradient(start.x, start.y, safeEndX, safeEndY, startColor, endColor, Shader.TileMode.CLAMP)
        }
    }

    override fun draw(canvas: Canvas) {
        val start = startPoint ?: return
        val end = endPoint ?: return
        val preview = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            alpha = opacity
            shader = createShader(start, end)
        }
        canvas.save()
        canvas.clipRect(0, 0, workspace.width, workspace.height)
        canvas.drawRect(0f, 0f, workspace.width.toFloat(), workspace.height.toFloat(), preview)
        canvas.restore()
        preview.shader = null
    }

    override fun toolPositionCoordinates(coordinate: PointF): PointF = coordinate

    public override fun resetInternalState() {
        startPoint = null
        endPoint = null
        workspace.invalidate()
    }

    override fun handleUpAnimations(coordinate: PointF?) = Unit
    override fun handleDownAnimations(coordinate: PointF?) = Unit
}"""
tool_path = base / "tools/implementation/GradientTool.kt"
if tool_path.exists():
    raise SystemExit(f"{tool_path} already exists; refusing to overwrite")
tool_path.write_text(tool, encoding="utf-8")

options_interface = base / "tools/options/GradientToolOptionsView.kt"
if options_interface.exists():
    raise SystemExit(f"{options_interface} already exists; refusing to overwrite")
options_interface.write_text("""package org.catrobat.paintroid.tools.options

interface GradientToolOptionsView {
    fun setCallback(callback: Callback)
    interface Callback {
        fun onGradientSettingsChanged(startColor: Int, endColor: Int, opacity: Int, radial: Boolean)
    }
}
""", encoding="utf-8")

options_view = base / "ui/tools/DefaultGradientToolOptionsView.kt"
if options_view.exists():
    raise SystemExit(f"{options_view} already exists; refusing to overwrite")
options_view.write_text("""package org.catrobat.paintroid.ui.tools

import android.app.AlertDialog
import android.graphics.Color
import android.view.LayoutInflater
import android.view.ViewGroup
import android.widget.Button
import android.widget.RadioGroup
import android.widget.SeekBar
import org.catrobat.paintroid.R
import org.catrobat.paintroid.tools.options.GradientToolOptionsView

class DefaultGradientToolOptionsView(layout: ViewGroup, initialColor: Int) : GradientToolOptionsView {
    private val startButton: Button
    private val endButton: Button
    private val modeGroup: RadioGroup
    private val opacity: SeekBar
    private var callback: GradientToolOptionsView.Callback? = null
    private var startColor = initialColor
    private var endColor = Color.WHITE
    private var radial = false
    private val palette = intArrayOf(Color.BLACK, Color.WHITE, Color.RED, Color.YELLOW, Color.GREEN, Color.CYAN, Color.BLUE, Color.MAGENTA)

    init {
        val view = LayoutInflater.from(layout.context).inflate(R.layout.dialog_pocketpaint_gradient_tool, layout)
        startButton = view.findViewById(R.id.gradient_start_color)
        endButton = view.findViewById(R.id.gradient_end_color)
        modeGroup = view.findViewById(R.id.gradient_mode_group)
        opacity = view.findViewById(R.id.gradient_opacity)
        startButton.setOnClickListener { chooseColor(true) }
        endButton.setOnClickListener { chooseColor(false) }
        modeGroup.setOnCheckedChangeListener { _, checkedId ->
            radial = checkedId == R.id.gradient_mode_radial
            notifyChanged()
        }
        opacity.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar, progress: Int, fromUser: Boolean) {
                notifyChanged()
            }
            override fun onStartTrackingTouch(seekBar: SeekBar) = Unit
            override fun onStopTrackingTouch(seekBar: SeekBar) = Unit
        })
        updateButtons()
    }

    private fun chooseColor(isStart: Boolean) {
        val names = arrayOf("Black", "White", "Red", "Yellow", "Green", "Cyan", "Blue", "Magenta")
        AlertDialog.Builder(startButton.context)
            .setTitle(if (isStart) "Start color" else "End color")
            .setItems(names) { _, which ->
                if (isStart) startColor = palette[which] else endColor = palette[which]
                updateButtons()
                notifyChanged()
            }.show()
    }

    private fun updateButtons() {
        startButton.setBackgroundColor(startColor)
        endButton.setBackgroundColor(endColor)
    }

    private fun notifyChanged() {
        callback?.onGradientSettingsChanged(startColor, endColor, opacity.progress.coerceIn(0, 255), radial)
    }

    override fun setCallback(callback: GradientToolOptionsView.Callback) {
        this.callback = callback
        notifyChanged()
    }
}
""", encoding="utf-8")

layout_xml = root / "Paintroid/src/main/res/layout/dialog_pocketpaint_gradient_tool.xml"
if layout_xml.exists():
    raise SystemExit(f"{layout_xml} already exists; refusing to overwrite")
layout_xml.write_text("""<?xml version="1.0" encoding="utf-8"?>
<ScrollView xmlns:android="http://schemas.android.com/apk/res/android"
    android:layout_width="match_parent" android:layout_height="match_parent">
    <LinearLayout android:layout_width="match_parent" android:layout_height="wrap_content"
        android:orientation="vertical" android:padding="12dp">
        <TextView android:layout_width="wrap_content" android:layout_height="wrap_content"
            android:text="Gradient colors" android:textStyle="bold" />
        <LinearLayout android:layout_width="match_parent" android:layout_height="wrap_content"
            android:orientation="horizontal">
            <Button android:id="@+id/gradient_start_color" android:layout_width="0dp"
                android:layout_height="48dp" android:layout_weight="1" android:text="Start" />
            <Button android:id="@+id/gradient_end_color" android:layout_width="0dp"
                android:layout_height="48dp" android:layout_weight="1" android:text="End" />
        </LinearLayout>
        <TextView android:layout_width="wrap_content" android:layout_height="wrap_content"
            android:text="Gradient type" android:textStyle="bold" />
        <RadioGroup android:id="@+id/gradient_mode_group" android:layout_width="match_parent"
            android:layout_height="wrap_content" android:orientation="horizontal">
            <RadioButton android:id="@+id/gradient_mode_linear" android:layout_width="wrap_content"
                android:layout_height="wrap_content" android:checked="true" android:text="Linear" />
            <RadioButton android:id="@+id/gradient_mode_radial" android:layout_width="wrap_content"
                android:layout_height="wrap_content" android:text="Radial" />
        </RadioGroup>
        <TextView android:layout_width="wrap_content" android:layout_height="wrap_content"
            android:text="Opacity" android:textStyle="bold" />
        <SeekBar android:id="@+id/gradient_opacity" android:layout_width="match_parent"
            android:layout_height="wrap_content" android:max="255" android:progress="255" />
    </LinearLayout>
</ScrollView>
""", encoding="utf-8")

tool_type = base / "tools/ToolType.kt"
edit(tool_type,
"""    FILL(
        R.string.button_fill,""",
"""    GRADIENT(
        R.string.button_gradient,
        R.string.help_content_gradient,
        R.drawable.ic_pocketpaint_tool_gradient,
        EnumSet.of(StateChange.ALL),
        R.id.pocketpaint_tools_gradient,
        INVALID_RESOURCE_ID,
        false
    ),
    FILL(
        R.string.button_fill,""")

factory = base / "tools/implementation/DefaultToolFactory.kt"
edit(factory,
"""import org.catrobat.paintroid.ui.tools.DefaultSmudgeToolOptionsView""",
"""import org.catrobat.paintroid.ui.tools.DefaultSmudgeToolOptionsView
import org.catrobat.paintroid.ui.tools.DefaultGradientToolOptionsView""")
edit(factory,
"""            ToolType.FILL -> FillTool(""",
"""            ToolType.GRADIENT -> GradientTool(
                DefaultGradientToolOptionsView(toolLayout, toolPaint.color),
                contextCallback,
                toolOptionsViewController,
                toolPaint,
                workspace,
                idlingResource,
                commandManager,
                DRAW_TIME_INIT
            )
            ToolType.FILL -> FillTool(""")

layout = root / "Paintroid/src/main/res/layout/pocketpaint_layout_bottom_bar.xml"
edit(layout,
"""</TableLayout>""",
"""    <TableRow
        android:layout_marginTop="16dp"
        android:layout_marginBottom="16dp">
        <LinearLayout
            android:id="@+id/pocketpaint_tools_gradient"
            tools:ignore="UseCompoundDrawables"
            style="@style/PocketPaintToolSelectionButton">
            <ImageView
                style="@style/PocketPaintToolSelectionButtonImageView"
                android:src="@drawable/ic_pocketpaint_tool_gradient"
                android:contentDescription="@string/button_gradient"/>
            <TextView
                style="@style/PocketPaintToolSelectionButtonTextView"
                android:text="@string/button_gradient"/>
        </LinearLayout>
    </TableRow>
</TableLayout>""")

strings = root / "Paintroid/src/main/res/values/string.xml"
edit(strings,
"""    <string name="button_brush">Brush</string>""",
"""    <string name="button_brush">Brush</string>
    <string name="button_gradient">Gradient</string>""")
edit(strings,
"""    <string name="help_content_brush">Tap on the symbols on the bottom bar to change the color or the brush size.</string>""",
"""    <string name="help_content_brush">Tap on the symbols on the bottom bar to change the color or the brush size.</string>
    <string name="help_content_gradient">Drag across the canvas to create a linear gradient from the current color to white.</string>""")

drawable = root / "Paintroid/src/main/res/drawable/ic_pocketpaint_tool_gradient.xml"
if drawable.exists():
    raise SystemExit(f"{drawable} already exists; refusing to overwrite")
drawable.write_text("""<vector xmlns:android="http://schemas.android.com/apk/res/android"
    android:width="24dp"
    android:height="24dp"
    android:viewportWidth="24"
    android:viewportHeight="24">
    <path
        android:fillColor="#FF000000"
        android:pathData="M4,5h16v14H4z" />
    <path
        android:fillColor="#FFFFFFFF"
        android:pathData="M6,7h2v10H6zM10,7h2v10h-2zM14,7h2v10h-2zM18,7h0v10h0z" />
</vector>
""", encoding="utf-8")

print("Arryn configurable GradientTool patch applied.")
