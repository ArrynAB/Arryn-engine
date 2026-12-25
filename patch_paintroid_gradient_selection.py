#!/usr/bin/env python3
"""Add a two-step rectangular area mode to Arryn's Paintroid gradient tool."""
from pathlib import Path
import sys

root = Path(sys.argv[1] if len(sys.argv) > 1 else "external/Paintroid")
base = root / "Paintroid/src/main/java/org/catrobat/paintroid"

def replace(path: Path, old: str, new: str, count: int = 1):
    source = path.read_text(encoding="utf-8")
    found = source.count(old)
    if found != count:
        raise SystemExit(f"{path}: expected {count} match(es), got {found}: {old[:100]!r}")
    path.write_text(source.replace(old, new, count), encoding="utf-8")

# Persist a rectangular clip region as primitive coordinates.
command = base / "command/implementation/GradientCommand.kt"
replace(command,
    "import android.graphics.RadialGradient\n",
    "import android.graphics.RadialGradient\nimport android.graphics.RectF\n")
replace(command,
    "    val radial: Boolean\n) : Command {",
    "    val radial: Boolean,\n    val clipLeft: Float = Float.NaN,\n    val clipTop: Float = Float.NaN,\n    val clipRight: Float = Float.NaN,\n    val clipBottom: Float = Float.NaN\n) : Command {")
replace(command,
    "        canvas.drawRect(0f, 0f, canvas.width.toFloat(), canvas.height.toFloat(), paint)",
    """        val hasClip = clipLeft.isFinite() && clipTop.isFinite() &&
            clipRight.isFinite() && clipBottom.isFinite()
        if (hasClip) {
            canvas.save()
            canvas.clipRect(RectF(clipLeft, clipTop, clipRight, clipBottom))
        }
        canvas.drawRect(0f, 0f, canvas.width.toFloat(), canvas.height.toFloat(), paint)
        if (hasClip) canvas.restore()""")

serializer = base / "command/serialization/GradientCommandSerializer.kt"
replace(serializer,
    "        output.writeBoolean(command.radial)\n",
    """        output.writeBoolean(command.radial)
        val hasClip = command.clipLeft.isFinite() && command.clipTop.isFinite() &&
            command.clipRight.isFinite() && command.clipBottom.isFinite()
        output.writeBoolean(hasClip)
        if (hasClip) {
            output.writeFloat(command.clipLeft)
            output.writeFloat(command.clipTop)
            output.writeFloat(command.clipRight)
            output.writeFloat(command.clipBottom)
        }
""")
replace(serializer,
    "        input.readBoolean()\n    )",
    """        input.readBoolean(),
        if (input.readBoolean()) input.readFloat() else Float.NaN,
        if (input.readBooleanForClipPlaceholder()) Float.NaN else Float.NaN
    )""") if False else None
# Replace the complete read constructor safely.
old_read = """    ): GradientCommand = GradientCommand(
        input.readFloat(),
        input.readFloat(),
        input.readFloat(),
        input.readFloat(),
        input.readInt(),
        input.readInt(),
        input.readInt(),
        input.readBoolean()
    )"""
new_read = """    ): GradientCommand {
        val startX = input.readFloat()
        val startY = input.readFloat()
        val endX = input.readFloat()
        val endY = input.readFloat()
        val startColor = input.readInt()
        val endColor = input.readInt()
        val opacity = input.readInt()
        val radial = input.readBoolean()
        val hasClip = input.readBoolean()
        val left = if (hasClip) input.readFloat() else Float.NaN
        val top = if (hasClip) input.readFloat() else Float.NaN
        val right = if (hasClip) input.readFloat() else Float.NaN
        val bottom = if (hasClip) input.readFloat() else Float.NaN
        return GradientCommand(startX, startY, endX, endY, startColor, endColor, opacity, radial,
            left, top, right, bottom)
    }"""
replace(serializer, old_read, new_read)

# Bump the image format version after the previous gradient patch has registered v3.
command_serializer = base / "command/serialization/CommandSerializer.kt"
replace(command_serializer, "const val CURRENT_IMAGE_VERSION = 3", "const val CURRENT_IMAGE_VERSION = 4")

# Add the checkbox state to the options callback and view.
options_interface = base / "tools/options/GradientToolOptionsView.kt"
replace(options_interface,
    "fun onGradientSettingsChanged(startColor: Int, endColor: Int, opacity: Int, radial: Boolean)",
    "fun onGradientSettingsChanged(startColor: Int, endColor: Int, opacity: Int, radial: Boolean, clipToSelection: Boolean)")

options_view = base / "ui/tools/DefaultGradientToolOptionsView.kt"
replace(options_view,
    "import android.widget.Button\n",
    "import android.widget.Button\nimport android.widget.CheckBox\n")
replace(options_view,
    "    private val opacity: SeekBar\n",
    "    private val opacity: SeekBar\n    private val clipSelection: CheckBox\n")
replace(options_view,
    "        opacity = view.findViewById(R.id.gradient_opacity)\n",
    "        opacity = view.findViewById(R.id.gradient_opacity)\n        clipSelection = view.findViewById(R.id.gradient_clip_selection)\n        clipSelection.setOnCheckedChangeListener { _, _ -> notifyChanged() }\n")
replace(options_view,
    "callback?.onGradientSettingsChanged(startColor, endColor, opacity.progress.coerceIn(0, 255), radial)",
    "callback?.onGradientSettingsChanged(startColor, endColor, opacity.progress.coerceIn(0, 255), radial, clipSelection.isChecked)")

layout = root / "Paintroid/src/main/res/layout/dialog_pocketpaint_gradient_tool.xml"
replace(layout,
    """        <TextView android:layout_width="wrap_content" android:layout_height="wrap_content"
            android:text="Opacity" android:textStyle="bold" />""",
    """        <CheckBox android:id="@+id/gradient_clip_selection"
            android:layout_width="match_parent" android:layout_height="wrap_content"
            android:text="Limit to drawn area (two drags)" />
        <TextView android:layout_width="wrap_content" android:layout_height="wrap_content"
            android:text="Opacity" android:textStyle="bold" />""")

# Two-step gesture: first drag defines a rectangle, second drag defines the gradient.
tool = base / "tools/implementation/GradientTool.kt"
replace(tool,
    "import android.graphics.PointF\n",
    "import android.graphics.PointF\nimport android.graphics.RectF\n")
replace(tool,
    "    private var radial = false\n",
    """    private var radial = false
    private var clipToSelection = false
    private var selectionStart: PointF? = null
    private var selectionEnd: PointF? = null
    private var selectingAreaThisGesture = false

    private val selectionRect: RectF?
        get() {
            val start = selectionStart ?: return null
            val end = selectionEnd ?: return null
            return RectF(
                minOf(start.x, end.x), minOf(start.y, end.y),
                maxOf(start.x, end.x), maxOf(start.y, end.y)
            ).takeIf { it.width() >= 1f && it.height() >= 1f }
        }
""")
replace(tool,
    "override fun onGradientSettingsChanged(startColor: Int, endColor: Int, opacity: Int, radial: Boolean) {",
    "override fun onGradientSettingsChanged(startColor: Int, endColor: Int, opacity: Int, radial: Boolean, clipToSelection: Boolean) {")
replace(tool,
    "        this.radial = radial\n        workspace.invalidate()",
    """        this.radial = radial
        this.clipToSelection = clipToSelection
        if (!clipToSelection) {
            selectionStart = null
            selectionEnd = null
        }
        workspace.invalidate()""")
replace(tool,
    """        startPoint = PointF(coordinate.x, coordinate.y)
        endPoint = PointF(coordinate.x, coordinate.y)
        workspace.invalidate()""",
    """        selectingAreaThisGesture = clipToSelection && selectionRect == null
        if (selectingAreaThisGesture) {
            selectionStart = PointF(coordinate.x, coordinate.y)
            selectionEnd = PointF(coordinate.x, coordinate.y)
            startPoint = null
            endPoint = null
        } else {
            startPoint = PointF(coordinate.x, coordinate.y)
            endPoint = PointF(coordinate.x, coordinate.y)
        }
        workspace.invalidate()""")
replace(tool,
    """        if (startPoint == null) return false
        super.handleMove(coordinate, shouldAnimate)
        endPoint = PointF(coordinate.x, coordinate.y)
        workspace.invalidate()""",
    """        if (selectingAreaThisGesture) {
            if (selectionStart == null) return false
            selectionEnd = PointF(coordinate.x, coordinate.y)
        } else {
            if (startPoint == null) return false
            endPoint = PointF(coordinate.x, coordinate.y)
        }
        super.handleMove(coordinate, shouldAnimate)
        workspace.invalidate()""")
replace(tool,
    """        val start = startPoint ?: return false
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
        return true""",
    """        if (selectingAreaThisGesture) {
            coordinate?.let { selectionEnd = PointF(it.x, it.y) }
            selectingAreaThisGesture = false
            startPoint = null
            endPoint = null
            super.handleUp(coordinate)
            workspace.invalidate()
            return true
        }
        val start = startPoint ?: return false
        val end = coordinate ?: endPoint ?: return false
        endPoint = PointF(end.x, end.y)
        if (workspace.contains(end) &&
            hypot((end.x - start.x).toDouble(), (end.y - start.y).toDouble()) >= 1.0
        ) {
            val clip = if (clipToSelection) selectionRect else null
            commandManager.addCommand(
                GradientCommand(start.x, start.y, end.x, end.y, startColor, endColor, opacity, radial,
                    clip?.left ?: Float.NaN, clip?.top ?: Float.NaN,
                    clip?.right ?: Float.NaN, clip?.bottom ?: Float.NaN)
            )
        }
        resetInternalState()
        super.handleUp(coordinate)
        return true""")
replace(tool,
    """        val start = startPoint ?: return
        val end = endPoint ?: return
        val preview = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            alpha = opacity
            shader = createShader(start, end)
        }
        canvas.save()
        canvas.clipRect(0, 0, workspace.width, workspace.height)
        canvas.drawRect(0f, 0f, workspace.width.toFloat(), workspace.height.toFloat(), preview)
        canvas.restore()
        preview.shader = null""",
    """        val area = selectionRect
        if (selectingAreaThisGesture && area != null) {
            val outline = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = Color.WHITE
                style = Paint.Style.STROKE
                strokeWidth = 2f
            }
            canvas.drawRect(area, outline)
            return
        }
        val start = startPoint ?: return
        val end = endPoint ?: return
        val preview = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            alpha = opacity
            shader = createShader(start, end)
        }
        canvas.save()
        canvas.clipRect(0, 0, workspace.width, workspace.height)
        if (clipToSelection && area != null) canvas.clipRect(area)
        canvas.drawRect(0f, 0f, workspace.width.toFloat(), workspace.height.toFloat(), preview)
        canvas.restore()
        preview.shader = null""")
replace(tool,
    """        startPoint = null
        endPoint = null
        workspace.invalidate()""",
    """        startPoint = null
        endPoint = null
        selectingAreaThisGesture = false
        workspace.invalidate()""")

# Version 4 adds clip bounds while retaining support for old version-3 gradients.
version_serializer = base / "command/serialization/VersionSerializer.kt"
source = version_serializer.read_text(encoding="utf-8")
if "private const val V4 = 4" not in source:
    source = source.replace("private const val V3 = 3", "private const val V3 = 3\\n        private const val V4 = 4", 1)
source = source.replace(
    "V3 -> serializer.readV3(serializer, kryo, input, type)\\n            // Enable when CURRENT_IMAGE_VERSION reached 4\\n            // CommandSerializationUtilities.CURRENT_IMAGE_VERSION -> serializer.readCurrentVersion(kryo, input, type)",
    "V3 -> serializer.readV3(serializer, kryo, input, type)\\n            V4 -> serializer.readCurrentVersion(kryo, input, type)"
)
version_serializer.write_text(source, encoding="utf-8")

serializer = base / "command/serialization/GradientCommandSerializer.kt"
source = serializer.read_text(encoding="utf-8")
marker = "    override fun readCurrentVersion("
if "override fun readV3(" not in source:
    legacy = """    override fun readV3(
        serializer: VersionSerializer<GradientCommand>,
        kryo: Kryo,
        input: Input,
        type: Class<out GradientCommand>
    ): GradientCommand = GradientCommand(
        input.readFloat(),
        input.readFloat(),
        input.readFloat(),
        input.readFloat(),
        input.readInt(),
        input.readInt(),
        input.readInt(),
        input.readBoolean()
    )

"""
    if source.count(marker) != 1:
        raise SystemExit("GradientCommandSerializer: readCurrentVersion marker missing")
    source = source.replace(marker, legacy + marker, 1)
serializer.write_text(source, encoding="utf-8")

print("Arryn gradient area-selection mode patch applied.")
