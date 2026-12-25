#!/usr/bin/env python3
"""Add the first interactive linear-gradient tool to the pinned Paintroid source."""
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
import kotlin.math.hypot

/** Interactive, replayable linear gradient tool. */
class GradientTool(
    contextCallback: ContextCallback,
    toolOptionsViewController: ToolOptionsViewController,
    toolPaint: ToolPaint,
    workspace: Workspace,
    idlingResource: CountingIdlingResource,
    commandManager: CommandManager,
    override var drawTime: Long
) : BaseTool(
    contextCallback,
    toolOptionsViewController,
    toolPaint,
    workspace,
    idlingResource,
    commandManager
) {
    override val toolType: ToolType = ToolType.GRADIENT
    private var startPoint: PointF? = null
    private var endPoint: PointF? = null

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
        if (workspace.contains(end) &&
            hypot((end.x - start.x).toDouble(), (end.y - start.y).toDouble()) >= 1.0
        ) {
            commandManager.addCommand(
                GradientCommand(
                    start.x, start.y, end.x, end.y,
                    toolPaint.color, Color.WHITE, 255, false
                )
            )
        }
        resetInternalState()
        super.handleUp(coordinate)
        return true
    }

    override fun draw(canvas: Canvas) {
        val start = startPoint ?: return
        val end = endPoint ?: return
        val preview = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            shader = LinearGradient(
                start.x, start.y, end.x, end.y,
                toolPaint.color, Color.WHITE, Shader.TileMode.CLAMP
            )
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

    override fun handleUpAnimations(coordinate: PointF?) {
        super.handleUp(coordinate)
    }

    override fun handleDownAnimations(coordinate: PointF?) {
        super.handleDown(coordinate)
    }
}
"""
tool_path = base / "tools/implementation/GradientTool.kt"
if tool_path.exists():
    raise SystemExit(f"{tool_path} already exists; refusing to overwrite")
tool_path.write_text(tool, encoding="utf-8")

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
"""            ToolType.FILL -> FillTool(""",
"""            ToolType.GRADIENT -> GradientTool(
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

print("Arryn interactive linear GradientTool patch applied.")
