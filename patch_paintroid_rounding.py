#!/usr/bin/env python3
"""Patch pinned Paintroid with Arryn's optional rounded-square setting."""
from pathlib import Path

root = Path(__import__("sys").argv[1] if len(__import__("sys").argv) > 1 else "external/Paintroid")

def edit(rel, old, new, count=1):
    p = root / rel
    s = p.read_text(encoding="utf-8")
    n = s.count(old)
    if n != count:
        raise SystemExit(f"{rel}: expected {count} occurrence(s), found {n}: {old[:100]!r}")
    p.write_text(s.replace(old, new, count), encoding="utf-8")

base = "Paintroid/src/main/java/org/catrobat/paintroid/"
edit(base + "tools/drawable/RectangleDrawable.kt",
'''class RectangleDrawable : ShapeDrawable {
    override fun draw(canvas: Canvas, shapeRect: RectF, drawPaint: Paint) {
        canvas.drawRect(shapeRect, drawPaint)
    }
}''',
'''class RectangleDrawable(var cornerRadiusPercent: Float = 0f) : ShapeDrawable {
    override fun draw(canvas: Canvas, shapeRect: RectF, drawPaint: Paint) {
        val radius = shapeRect.let { minOf(it.width(), it.height()) } *
            cornerRadiusPercent.coerceIn(0f, 50f) / 100f
        if (radius > 0f) {
            canvas.drawRoundRect(shapeRect, radius, radius, drawPaint)
        } else {
            canvas.drawRect(shapeRect, drawPaint)
        }
    }
}''')

edit(base + "tools/options/ShapeToolOptionsView.kt",
'''    fun setShapeOutlineWidth(outlineWidth: Int)

    fun setCallback(callback: Callback)''',
'''    fun setShapeOutlineWidth(outlineWidth: Int)

    fun setCornerRoundingEnabled(enabled: Boolean)

    fun setCornerRadius(radiusPercent: Int)

    fun setCallback(callback: Callback)''')
edit(base + "tools/options/ShapeToolOptionsView.kt",
'''        fun setOutlineWidth(outlineWidth: Int)
    }''',
'''        fun setOutlineWidth(outlineWidth: Int)

        fun setCornerRounding(enabled: Boolean, radiusPercent: Int)
    }''')

edit(base + "tools/implementation/ShapeTool.kt",
'''private const val BUNDLE_OUTLINE_WIDTH = "OUTLINE_WIDTH"
private const val STROKE_MITER_MULTIPLICATOR''',
'''private const val BUNDLE_OUTLINE_WIDTH = "OUTLINE_WIDTH"
private const val BUNDLE_CORNER_ROUNDING_ENABLED = "CORNER_ROUNDING_ENABLED"
private const val BUNDLE_CORNER_RADIUS_PERCENT = "CORNER_RADIUS_PERCENT"
private const val STROKE_MITER_MULTIPLICATOR''')
edit(base + "tools/implementation/ShapeTool.kt",
'''    private var shapeOutlineWidth = DEFAULT_OUTLINE_WIDTH
    val shapeBitmapPaint''',
'''    private var shapeOutlineWidth = DEFAULT_OUTLINE_WIDTH
    private var cornerRoundingEnabled = false
    private var cornerRadiusPercent = 20
    val shapeBitmapPaint''')
edit(base + "tools/implementation/ShapeTool.kt",
'''                override fun setOutlineWidth(outlineWidth: Int) {
                    shapeOutlineWidth = outlineWidth
                    workspace.invalidate()
                }
            })''',
'''                override fun setOutlineWidth(outlineWidth: Int) {
                    shapeOutlineWidth = outlineWidth
                    workspace.invalidate()
                }

                override fun setCornerRounding(enabled: Boolean, radiusPercent: Int) {
                    cornerRoundingEnabled = enabled
                    cornerRadiusPercent = radiusPercent.coerceIn(0, 50)
                    updateRectangleCornerRadius()
                    workspace.invalidate()
                }
            })''')
edit(base + "tools/implementation/ShapeTool.kt",
'''    fun setBaseShape(shape: DrawableShape) {
        baseShape = shape
        shapeDrawable = drawableFactory.createDrawable(shape)
    }''',
'''    fun setBaseShape(shape: DrawableShape) {
        baseShape = shape
        shapeDrawable = drawableFactory.createDrawable(shape)
        updateRectangleCornerRadius()
    }

    private fun updateRectangleCornerRadius() {
        (shapeDrawable as? org.catrobat.paintroid.tools.drawable.RectangleDrawable)
            ?.cornerRadiusPercent = if (cornerRoundingEnabled && baseShape == DrawableShape.RECTANGLE) {
                cornerRadiusPercent.toFloat()
            } else {
                0f
            }
    }''')
edit(base + "tools/implementation/ShapeTool.kt",
'''            putInt(BUNDLE_OUTLINE_WIDTH, shapeOutlineWidth)
        }''',
'''            putInt(BUNDLE_OUTLINE_WIDTH, shapeOutlineWidth)
            putBoolean(BUNDLE_CORNER_ROUNDING_ENABLED, cornerRoundingEnabled)
            putInt(BUNDLE_CORNER_RADIUS_PERCENT, cornerRadiusPercent)
        }''')
edit(base + "tools/implementation/ShapeTool.kt",
'''        val newShapeOutlineWidth = bundle?.getInt(BUNDLE_OUTLINE_WIDTH) ?: return
        if (baseShape != newBaseShape || shapeDrawType != newShapeDrawType) {''',
'''        val newShapeOutlineWidth = bundle?.getInt(BUNDLE_OUTLINE_WIDTH) ?: return
        cornerRoundingEnabled = bundle.getBoolean(BUNDLE_CORNER_ROUNDING_ENABLED, false)
        cornerRadiusPercent = bundle.getInt(BUNDLE_CORNER_RADIUS_PERCENT, 20).coerceIn(0, 50)
        if (baseShape != newBaseShape || shapeDrawType != newShapeDrawType) {''')
edit(base + "tools/implementation/ShapeTool.kt",
'''            shapeToolOptionsView.setShapeOutlineWidth(newShapeOutlineWidth)
        }
    }''',
'''            shapeToolOptionsView.setShapeOutlineWidth(newShapeOutlineWidth)
        }
        updateRectangleCornerRadius()
        shapeToolOptionsView.setCornerRoundingEnabled(cornerRoundingEnabled)
        shapeToolOptionsView.setCornerRadius(cornerRadiusPercent)
    }''')

layout = "Paintroid/src/main/res/layout/dialog_pocketpaint_shapes.xml"
edit(layout,
'''                </LinearLayout>
            </LinearLayout>
        </LinearLayout>
        <RelativeLayout''',
'''                </LinearLayout>

                <LinearLayout
                    android:id="@+id/pocketpaint_corner_rounding_container"
                    style="@style/PocketPaintToolSection"
                    android:orientation="vertical">

                    <CheckBox
                        android:id="@+id/pocketpaint_corner_rounding_checkbox"
                        android:layout_width="match_parent"
                        android:layout_height="wrap_content"
                        android:text="@string/shape_tool_rounded_corners" />

                    <TextView
                        android:id="@+id/pocketpaint_corner_radius_label"
                        style="@style/PocketPaintToolSubtitle"
                        android:text="@string/shape_tool_corner_radius" />

                    <SeekBar
                        android:id="@+id/pocketpaint_corner_radius_seek_bar"
                        android:layout_width="match_parent"
                        android:layout_height="wrap_content"
                        android:max="50"
                        android:progress="20" />
                </LinearLayout>
            </LinearLayout>
        </LinearLayout>
        <RelativeLayout''')

# Temporary diagnostic footer: confirms whether the options ScrollView can reach its end.
edit(layout,
'''        </RelativeLayout>
    </LinearLayout>
</ScrollView>''',
'''        </RelativeLayout>
        <LinearLayout
            android:id="@+id/arryn_scroll_test_footer"
            android:layout_width="match_parent"
            android:layout_height="240dp"
            android:gravity="center"
            android:background="#FFF0F0"
            android:orientation="vertical">
            <TextView
                android:layout_width="wrap_content"
                android:layout_height="wrap_content"
                android:text="SCROLL TEST — END OF PANEL"
                android:textStyle="bold"
                android:textColor="#A83232" />
        </LinearLayout>
    </LinearLayout>
</ScrollView>''')

edit(base + "ui/tools/DefaultShapeToolOptionsView.kt",
'''import android.view.View
import android.view.ViewGroup''',
'''import android.view.View
import android.view.ViewGroup
import android.widget.CheckBox''')
edit(base + "ui/tools/DefaultShapeToolOptionsView.kt",
'''    private val shapeToolOptionsView: View
    private var changeSizeShapeSizeChipVisible''',
'''    private val shapeToolOptionsView: View
    private val cornerRoundingCheckBox: CheckBox
    private val cornerRadiusSeekBar: AppCompatSeekBar
    private val cornerRoundingContainer: View
    private var changeSizeShapeSizeChipVisible''')
edit(base + "ui/tools/DefaultShapeToolOptionsView.kt",
'''            shapeToolOptionsView = findViewById(R.id.pocketpaint_layout_shape_tool_options)
        }''',
'''            shapeToolOptionsView = findViewById(R.id.pocketpaint_layout_shape_tool_options)
            cornerRoundingCheckBox = findViewById(R.id.pocketpaint_corner_rounding_checkbox)
            cornerRadiusSeekBar = findViewById(R.id.pocketpaint_corner_radius_seek_bar)
            cornerRoundingContainer = findViewById(R.id.pocketpaint_corner_rounding_container)
        }''')
edit(base + "ui/tools/DefaultShapeToolOptionsView.kt",
'''        starButton.setOnClickListener { onShapeClicked(DrawableShape.STAR) }
        fillButton''',
'''        starButton.setOnClickListener { onShapeClicked(DrawableShape.STAR) }
        cornerRoundingCheckBox.setOnCheckedChangeListener { _, checked ->
            cornerRadiusSeekBar.visibility = if (checked) View.VISIBLE else View.GONE
            callback?.setCornerRounding(checked, cornerRadiusSeekBar.progress)
        }
        cornerRadiusSeekBar.max = 50
        cornerRadiusSeekBar.progress = 20
        cornerRadiusSeekBar.visibility = View.GONE
        cornerRadiusSeekBar.setOnSeekBarChangeListener(object : OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar, progress: Int, fromUser: Boolean) {
                callback?.setCornerRounding(cornerRoundingCheckBox.isChecked, progress)
            }
            override fun onStartTrackingTouch(seekBar: SeekBar) = Unit
            override fun onStopTrackingTouch(seekBar: SeekBar) = Unit
        })
        cornerRoundingContainer.visibility = View.GONE
        fillButton''')
edit(base + "ui/tools/DefaultShapeToolOptionsView.kt",
'''    private fun setShapeToolDialogTitle(title: Int) {
        shapeToolDialogTitle.setText(title)
    }''',
'''    private fun setShapeToolDialogTitle(title: Int) {
        shapeToolDialogTitle.setText(title)
    }

    override fun setCornerRoundingEnabled(enabled: Boolean) {
        if (cornerRoundingCheckBox.isChecked != enabled) {
            cornerRoundingCheckBox.isChecked = enabled
        }
        cornerRadiusSeekBar.visibility = if (enabled) View.VISIBLE else View.GONE
    }

    override fun setCornerRadius(radiusPercent: Int) {
        cornerRadiusSeekBar.progress = radiusPercent.coerceIn(0, 50)
    }''')
edit(base + "ui/tools/DefaultShapeToolOptionsView.kt",
'''        when (shape) {
            DrawableShape.RECTANGLE -> {
                squareButton.isSelected = true''',
'''        cornerRoundingContainer.visibility = if (shape == DrawableShape.RECTANGLE) View.VISIBLE else View.GONE
        when (shape) {
            DrawableShape.RECTANGLE -> {
                squareButton.isSelected = true''')

edit("Paintroid/src/main/res/values/string.xml",
'''    <string name="shape_tool_dialog_rect_title">Rectangle</string>''',
'''    <string name="shape_tool_rounded_corners">Rounded corners</string>
    <string name="shape_tool_corner_radius">Corner radius (%)</string>
    <string name="shape_tool_dialog_rect_title">Rectangle</string>''')

edit(base + "tools/implementation/ShapeTool.kt",
'''            val command = commandFactory.createGeometricFillCommand(
                shapeDrawable,''',
'''            val commandDrawable = drawableFactory.createDrawable(baseShape)
            (commandDrawable as? org.catrobat.paintroid.tools.drawable.RectangleDrawable)
                ?.cornerRadiusPercent = if (cornerRoundingEnabled && baseShape == DrawableShape.RECTANGLE) {
                    cornerRadiusPercent.toFloat()
                } else {
                    0f
                }
            val command = commandFactory.createGeometricFillCommand(
                commandDrawable,''')

edit(base + "command/serialization/CommandSerializer.kt",
'''        const val CURRENT_IMAGE_VERSION = 2''',
'''        const val CURRENT_IMAGE_VERSION = 3''')
edit(base + "command/serialization/GeometricFillCommandSerializer.kt",
'''        override fun write(kryo: Kryo, output: Output, command: RectangleDrawable) {
            // Has no member variables to save
        }''',
'''        override fun write(kryo: Kryo, output: Output, command: RectangleDrawable) {
            output.writeFloat(command.cornerRadiusPercent)
        }

        override fun readV1(serializer: VersionSerializer<RectangleDrawable>, kryo: Kryo, input: Input, type: Class<out RectangleDrawable>): RectangleDrawable =
            RectangleDrawable()

        override fun readV2(serializer: VersionSerializer<RectangleDrawable>, kryo: Kryo, input: Input, type: Class<out RectangleDrawable>): RectangleDrawable =
            RectangleDrawable()''')
edit(base + "command/serialization/GeometricFillCommandSerializer.kt",
'''        override fun readCurrentVersion(kryo: Kryo, input: Input, type: Class<out RectangleDrawable>): RectangleDrawable =
            RectangleDrawable()''',
'''        override fun readCurrentVersion(kryo: Kryo, input: Input, type: Class<out RectangleDrawable>): RectangleDrawable =
            RectangleDrawable(input.readFloat())''')

print("Arryn rounded-square controls, rendering, state restore, and image serialization patch applied.")
