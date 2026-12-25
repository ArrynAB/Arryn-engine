#!/usr/bin/env python3
"""Replace the experimental rectangle limiter with four-stop, connected-region gradients."""
from pathlib import Path
import sys

root = Path(sys.argv[1] if len(sys.argv) > 1 else "external/Paintroid")
base = root / "Paintroid/src/main/java/org/catrobat/paintroid"

def replace(path, old, new, count=1):
    s = path.read_text(encoding="utf-8")
    n = s.count(old)
    if n != count:
        raise SystemExit(f"{path}: expected {count} match(es), got {n}: {old[:100]!r}")
    path.write_text(s.replace(old, new, count), encoding="utf-8")

command = base / "command/implementation/GradientCommand.kt"
command.write_text("""package org.catrobat.paintroid.command.implementation

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.PorterDuff
import android.graphics.PorterDuffXfermode
import android.graphics.RadialGradient
import android.graphics.Shader
import android.graphics.Point
import android.graphics.Color
import org.catrobat.paintroid.command.Command
import org.catrobat.paintroid.contract.LayerContracts
import kotlin.math.abs
import kotlin.math.hypot

/** Four-stop gradient, optionally restricted to the connected color region under the first tap. */
class GradientCommand(
    val startX: Float, val startY: Float, val endX: Float, val endY: Float,
    val startColor: Int, val middleColor1: Int, val middleColor2: Int, val endColor: Int,
    val opacity: Int, val radial: Boolean,
    val fillRegion: Boolean = false, val seedX: Int = 0, val seedY: Int = 0,
    val colorTolerance: Float = 61.2f
) : Command {
    companion object {\n        fun createRegionMask(source: Bitmap, seedX: Int, seedY: Int, colorTolerance: Float = 61.2f): Bitmap {
        val w = source.width
        val h = source.height
        val count = w * h
        val pixels = IntArray(count)
        source.getPixels(pixels, 0, w, 0, 0, w, h)
        val maskPixels = IntArray(count)
        val queue = IntArray(count)
        val sx = seedX.coerceIn(0, w - 1)
        val sy = seedY.coerceIn(0, h - 1)
        val seed = pixels[sy * w + sx]
        val threshold = colorTolerance.coerceAtLeast(0f)
        fun matches(c: Int): Boolean =
            abs(Color.red(c) - Color.red(seed)) +
            abs(Color.green(c) - Color.green(seed)) +
            abs(Color.blue(c) - Color.blue(seed)) <= threshold
        var head = 0
        var tail = 0
        val first = sy * w + sx
        queue[tail++] = first
        maskPixels[first] = Color.WHITE
        while (head < tail) {
            val p = queue[head++]
            val x = p % w
            val y = p / w
            if (x > 0) {
                val q = p - 1
                if (maskPixels[q] == 0 && matches(pixels[q])) { maskPixels[q] = Color.WHITE; queue[tail++] = q }
            }
            if (x + 1 < w) {
                val q = p + 1
                if (maskPixels[q] == 0 && matches(pixels[q])) { maskPixels[q] = Color.WHITE; queue[tail++] = q }
            }
            if (y > 0) {
                val q = p - w
                if (maskPixels[q] == 0 && matches(pixels[q])) { maskPixels[q] = Color.WHITE; queue[tail++] = q }
            }
            if (y + 1 < h) {
                val q = p + w
                if (maskPixels[q] == 0 && matches(pixels[q])) { maskPixels[q] = Color.WHITE; queue[tail++] = q }
            }
        }
        return Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).also {
            it.setPixels(maskPixels, 0, w, 0, 0, w, h)
        }
    }

    }\n\n    override fun run(canvas: Canvas, layerModel: LayerContracts.Model) {
        val colors = intArrayOf(startColor, middleColor1, middleColor2, endColor)
        val stops = floatArrayOf(0f, 1f / 3f, 2f / 3f, 1f)
        val shader: Shader = if (radial) {
            RadialGradient(startX, startY,
                hypot((endX - startX).toDouble(), (endY - startY).toDouble()).toFloat().coerceAtLeast(1f),
                colors, stops, Shader.TileMode.CLAMP)
        } else {
            LinearGradient(startX, startY, if (startX == endX && startY == endY) startX + 1f else endX,
                if (startX == endX && startY == endY) startY else endY,
                colors, stops, Shader.TileMode.CLAMP)
        }
        val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            alpha = opacity.coerceIn(0, 255)
            this.shader = shader
        }
        if (!fillRegion) {
            canvas.drawRect(0f, 0f, canvas.width.toFloat(), canvas.height.toFloat(), paint)
            paint.shader = null
            return
        }
        val bitmap = layerModel.currentLayer?.bitmap ?: return
        val mask = createRegionMask(bitmap, seedX, seedY, colorTolerance)
        val checkpoint = canvas.saveLayer(0f, 0f, canvas.width.toFloat(), canvas.height.toFloat(), null)
        canvas.drawRect(0f, 0f, canvas.width.toFloat(), canvas.height.toFloat(), paint)
        paint.shader = null
        paint.xfermode = PorterDuffXfermode(PorterDuff.Mode.DST_IN)
        canvas.drawBitmap(mask, 0f, 0f, paint)
        paint.xfermode = null
        canvas.restoreToCount(checkpoint)
        mask.recycle()
    }

    override fun freeResources() = Unit
}
""", encoding="utf-8")

serializer = base / "command/serialization/GradientCommandSerializer.kt"
serializer.write_text("""package org.catrobat.paintroid.command.serialization

import com.esotericsoftware.kryo.Kryo
import com.esotericsoftware.kryo.io.Input
import com.esotericsoftware.kryo.io.Output
import org.catrobat.paintroid.command.implementation.GradientCommand

class GradientCommandSerializer(version: Int) : VersionSerializer<GradientCommand>(version) {
    override fun write(kryo: Kryo, output: Output, command: GradientCommand) {
        output.writeFloat(command.startX); output.writeFloat(command.startY)
        output.writeFloat(command.endX); output.writeFloat(command.endY)
        output.writeInt(command.startColor); output.writeInt(command.endColor)
        output.writeInt(command.opacity); output.writeBoolean(command.radial)
        output.writeInt(command.middleColor1); output.writeInt(command.middleColor2)
        output.writeBoolean(command.fillRegion)
        output.writeInt(command.seedX); output.writeInt(command.seedY)
        output.writeFloat(command.colorTolerance)
    }

    override fun read(kryo: Kryo, input: Input, type: Class<out GradientCommand>): GradientCommand =
        super.handleVersions(this, kryo, input, type)

    override fun readV3(
        serializer: VersionSerializer<GradientCommand>, kryo: Kryo, input: Input,
        type: Class<out GradientCommand>
    ): GradientCommand {
        val sx = input.readFloat(); val sy = input.readFloat()
        val ex = input.readFloat(); val ey = input.readFloat()
        val first = input.readInt(); val last = input.readInt()
        val opacity = input.readInt(); val radial = input.readBoolean()
        return GradientCommand(sx, sy, ex, ey, first, first, last, last, opacity, radial)
    }

    override fun readCurrentVersion(
        kryo: Kryo, input: Input, type: Class<out GradientCommand>
    ): GradientCommand {
        val sx = input.readFloat(); val sy = input.readFloat()
        val ex = input.readFloat(); val ey = input.readFloat()
        val first = input.readInt(); val last = input.readInt()
        val opacity = input.readInt(); val radial = input.readBoolean()
        val middle1 = input.readInt(); val middle2 = input.readInt()
        val fill = input.readBoolean()
        val seedX = input.readInt(); val seedY = input.readInt()
        val tolerance = input.readFloat()
        return GradientCommand(sx, sy, ex, ey, first, middle1, middle2, last,
            opacity, radial, fill, seedX, seedY, tolerance)
    }
}
""", encoding="utf-8")

tool = base / "tools/implementation/GradientTool.kt"
s = tool.read_text(encoding="utf-8")
replace(tool,
"    private var endColor = Color.WHITE\n",
"    private var middleColor1 = Color.RED\n    private var middleColor2 = Color.BLUE\n    private var endColor = Color.WHITE\n    private var fillRegion = false\n    private var seedPoint: PointF? = null\n")
replace(tool,
"override fun onGradientSettingsChanged(startColor: Int, endColor: Int, opacity: Int, radial: Boolean)",
"override fun onGradientSettingsChanged(startColor: Int, middleColor1: Int, middleColor2: Int, endColor: Int, opacity: Int, radial: Boolean, fillRegion: Boolean)")
replace(tool,
"        this.endColor = endColor\n        this.opacity",
"        this.middleColor1 = middleColor1\n        this.middleColor2 = middleColor2\n        this.endColor = endColor\n        this.fillRegion = fillRegion\n        this.opacity")
replace(tool,
"        startPoint = PointF(coordinate.x, coordinate.y)\n",
"        startPoint = PointF(coordinate.x, coordinate.y)\n        seedPoint = PointF(coordinate.x, coordinate.y)\n")
replace(tool,
"GradientCommand(start.x, start.y, end.x, end.y, startColor, endColor, opacity, radial)",
"""GradientCommand(start.x, start.y, end.x, end.y, startColor, middleColor1, middleColor2,
                    endColor, opacity, radial, fillRegion, seedPoint?.x?.toInt() ?: start.x.toInt(),
                    seedPoint?.y?.toInt() ?: start.y.toInt())""")
replace(tool,
"RadialGradient(start.x, start.y, radius, startColor, endColor, Shader.TileMode.CLAMP)",
"RadialGradient(start.x, start.y, radius, intArrayOf(startColor, middleColor1, middleColor2, endColor), floatArrayOf(0f, 1f / 3f, 2f / 3f, 1f), Shader.TileMode.CLAMP)")
replace(tool,
"LinearGradient(start.x, start.y, safeEndX, safeEndY, startColor, endColor, Shader.TileMode.CLAMP)",
"LinearGradient(start.x, start.y, safeEndX, safeEndY, intArrayOf(startColor, middleColor1, middleColor2, endColor), floatArrayOf(0f, 1f / 3f, 2f / 3f, 1f), Shader.TileMode.CLAMP)")
replace(tool,
"        endPoint = null\n        workspace.invalidate()",
"        endPoint = null\n        seedPoint = null\n        workspace.invalidate()")

# Cache the connected-region mask for the live preview; never rebuild it per frame.
replace(tool,
"    private var seedPoint: PointF? = null\\n",
"    private var seedPoint: PointF? = null\\n    private var previewMask: Bitmap? = null\\n")
replace(tool,
"import android.graphics.Canvas\\n",
"import android.graphics.Canvas\\nimport android.graphics.Bitmap\\nimport android.graphics.PorterDuff\\nimport android.graphics.PorterDuffXfermode\\n")
replace(tool,
"        this.fillRegion = fillRegion\\n        this.opacity",
"        this.fillRegion = fillRegion\\n        refreshPreviewMask()\\n        this.opacity")
replace(tool,
"        startPoint = PointF(coordinate.x, coordinate.y)\\n        seedPoint = PointF(coordinate.x, coordinate.y)\\n",
"        startPoint = PointF(coordinate.x, coordinate.y)\\n        seedPoint = PointF(coordinate.x, coordinate.y)\\n        refreshPreviewMask()\\n")
replace(tool,
"        endPoint = null\\n        seedPoint = null\\n        workspace.invalidate()",
"        endPoint = null\\n        seedPoint = null\\n        previewMask?.recycle()\\n        previewMask = null\\n        workspace.invalidate()")
const drawOld = """        canvas.save()
        canvas.clipRect(0, 0, workspace.width, workspace.height)
        canvas.drawRect(0f, 0f, workspace.width.toFloat(), workspace.height.toFloat(), preview)
        canvas.restore()
        preview.shader = null""";
const drawNew = """        canvas.save()
        canvas.clipRect(0, 0, workspace.width, workspace.height)
        val mask = previewMask
        if (fillRegion && mask != null) {
            val layer = canvas.saveLayer(0f, 0f, workspace.width.toFloat(), workspace.height.toFloat(), null)
            canvas.drawRect(0f, 0f, workspace.width.toFloat(), workspace.height.toFloat(), preview)
            preview.shader = null
            preview.xfermode = PorterDuffXfermode(PorterDuff.Mode.DST_IN)
            canvas.drawBitmap(mask, 0f, 0f, preview)
            preview.xfermode = null
            canvas.restoreToCount(layer)
        } else {
            canvas.drawRect(0f, 0f, workspace.width.toFloat(), workspace.height.toFloat(), preview)
        }
        canvas.restore()
        preview.shader = null""";
replace(tool, drawOld, drawNew)
replace(tool, "    override fun draw(canvas: Canvas) {", """    private fun refreshPreviewMask() {
        previewMask?.recycle()
        previewMask = null
        if (!fillRegion) return
        val seed = seedPoint ?: return
        val source = workspace.bitmapOfCurrentLayer ?: return
        previewMask = GradientCommand.createRegionMask(source, seed.x.toInt(), seed.y.toInt())
    }

    override fun draw(canvas: Canvas) {""")
optionsInterface = base / "tools/options/GradientToolOptionsView.kt"
replace(optionsInterface,
"fun onGradientSettingsChanged(startColor: Int, endColor: Int, opacity: Int, radial: Boolean)",
"fun onGradientSettingsChanged(startColor: Int, middleColor1: Int, middleColor2: Int, endColor: Int, opacity: Int, radial: Boolean, fillRegion: Boolean)")
optionsView = base / "ui/tools/DefaultGradientToolOptionsView.kt"
optionsView.write_text("""package org.catrobat.paintroid.ui.tools

import android.app.AlertDialog
import android.graphics.Color
import android.view.LayoutInflater
import android.view.ViewGroup
import android.widget.Button
import android.widget.CheckBox
import android.widget.RadioGroup
import android.widget.SeekBar
import org.catrobat.paintroid.R
import org.catrobat.paintroid.tools.options.GradientToolOptionsView

class DefaultGradientToolOptionsView(layout: ViewGroup, initialColor: Int) : GradientToolOptionsView {
    private val buttons: List<Button>
    private val modeGroup: RadioGroup
    private val opacity: SeekBar
    private val region: CheckBox
    private var callback: GradientToolOptionsView.Callback? = null
    private val colors = intArrayOf(initialColor, Color.RED, Color.BLUE, Color.WHITE)
    private var radial = false
    private val palette = intArrayOf(Color.BLACK, Color.WHITE, Color.RED, Color.YELLOW, Color.GREEN, Color.CYAN, Color.BLUE, Color.MAGENTA)
    init {
        val view = LayoutInflater.from(layout.context).inflate(R.layout.dialog_pocketpaint_gradient_tool, layout)
        buttons = listOf(view.findViewById(R.id.gradient_start_color), view.findViewById(R.id.gradient_middle1_color),
            view.findViewById(R.id.gradient_middle2_color), view.findViewById(R.id.gradient_end_color))
        modeGroup = view.findViewById(R.id.gradient_mode_group)
        opacity = view.findViewById(R.id.gradient_opacity)
        region = view.findViewById(R.id.gradient_clip_selection)
        buttons.forEachIndexed { index, button -> button.setOnClickListener { chooseColor(index) } }
        modeGroup.setOnCheckedChangeListener { _, id -> radial = id == R.id.gradient_mode_radial; notifyChanged() }
        region.setOnCheckedChangeListener { _, _ -> notifyChanged() }
        opacity.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar, progress: Int, fromUser: Boolean) = notifyChanged()
            override fun onStartTrackingTouch(seekBar: SeekBar) = Unit
            override fun onStopTrackingTouch(seekBar: SeekBar) = Unit
        })
        updateButtons()
    }
    private fun chooseColor(index: Int) {
        val names = arrayOf("Black", "White", "Red", "Yellow", "Green", "Cyan", "Blue", "Magenta")
        AlertDialog.Builder(buttons[index].context).setTitle("Color stop ${index + 1}")
            .setItems(names) { _, which -> colors[index] = palette[which]; updateButtons(); notifyChanged() }.show()
    }
    private fun updateButtons() { buttons.forEachIndexed { i, b -> b.setBackgroundColor(colors[i]); b.text = "Color ${i + 1}" } }
    private fun notifyChanged() { callback?.onGradientSettingsChanged(colors[0], colors[1], colors[2], colors[3],
        opacity.progress.coerceIn(0, 255), radial, region.isChecked) }
    override fun setCallback(callback: GradientToolOptionsView.Callback) { this.callback = callback; notifyChanged() }
}
""", encoding="utf-8")
layout = root / "Paintroid/src/main/res/layout/dialog_pocketpaint_gradient_tool.xml"
layout.write_text("""<?xml version="1.0" encoding="utf-8"?>
<ScrollView xmlns:android="http://schemas.android.com/apk/res/android"
 android:layout_width="match_parent" android:layout_height="match_parent">
 <LinearLayout android:layout_width="match_parent" android:layout_height="wrap_content"
  android:orientation="vertical" android:padding="12dp">
  <TextView android:layout_width="wrap_content" android:layout_height="wrap_content" android:text="Four gradient colors" android:textStyle="bold"/>
  <LinearLayout android:layout_width="match_parent" android:layout_height="wrap_content" android:orientation="horizontal">
   <Button android:id="@+id/gradient_start_color" android:layout_width="0dp" android:layout_height="48dp" android:layout_weight="1" android:text="Color 1"/>
   <Button android:id="@+id/gradient_middle1_color" android:layout_width="0dp" android:layout_height="48dp" android:layout_weight="1" android:text="Color 2"/>
   <Button android:id="@+id/gradient_middle2_color" android:layout_width="0dp" android:layout_height="48dp" android:layout_weight="1" android:text="Color 3"/>
   <Button android:id="@+id/gradient_end_color" android:layout_width="0dp" android:layout_height="48dp" android:layout_weight="1" android:text="Color 4"/>
  </LinearLayout>
  <TextView android:layout_width="wrap_content" android:layout_height="wrap_content" android:text="Gradient type" android:textStyle="bold"/>
  <RadioGroup android:id="@+id/gradient_mode_group" android:layout_width="match_parent" android:layout_height="wrap_content" android:orientation="horizontal">
   <RadioButton android:id="@+id/gradient_mode_linear" android:layout_width="wrap_content" android:layout_height="wrap_content" android:checked="true" android:text="Linear"/>
   <RadioButton android:id="@+id/gradient_mode_radial" android:layout_width="wrap_content" android:layout_height="wrap_content" android:text="Radial"/>
  </RadioGroup>
  <CheckBox android:id="@+id/gradient_clip_selection" android:layout_width="match_parent" android:layout_height="wrap_content" android:text="Fill only connected area under tap"/>
  <TextView android:layout_width="wrap_content" android:layout_height="wrap_content" android:text="Opacity" android:textStyle="bold"/>
  <SeekBar android:id="@+id/gradient_opacity" android:layout_width="match_parent" android:layout_height="wrap_content" android:max="255" android:progress="255"/>
 </LinearLayout>
</ScrollView>
""", encoding="utf-8")

cs = base / "command/serialization/CommandSerializer.kt"
replace(cs, "const val CURRENT_IMAGE_VERSION = 3", "const val CURRENT_IMAGE_VERSION = 4")
vs = base / "command/serialization/VersionSerializer.kt"
s = vs.read_text(encoding="utf-8")
if "private const val V4 = 4" not in s:
    s = s.replace("private const val V3 = 3", "private const val V3 = 3\n        private const val V4 = 4", 1)
s = s.replace(
"V3 -> serializer.readV3(serializer, kryo, input, type)\n            // Enable when CURRENT_IMAGE_VERSION reached 4\n            // CommandSerializationUtilities.CURRENT_IMAGE_VERSION -> serializer.readCurrentVersion(kryo, input, type)",
"V3 -> serializer.readV3(serializer, kryo, input, type)\n            V4 -> serializer.readCurrentVersion(kryo, input, type)")
vs.write_text(s, encoding="utf-8")
print("Four-stop connected-region gradient patch applied.")
