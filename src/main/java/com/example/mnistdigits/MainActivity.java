package com.example.mnistdigits;

import android.content.res.AssetFileDescriptor;
import android.graphics.Bitmap;
import android.os.Bundle;
import android.os.SystemClock;
import android.widget.Button;
import android.widget.RadioGroup;
import android.widget.TextView;
import android.widget.Toast;

import androidx.appcompat.app.AppCompatActivity;

import com.nex3z.fingerpaintview.FingerPaintView;

import org.tensorflow.lite.Interpreter;

import java.io.FileInputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;

public class MainActivity extends AppCompatActivity {

    private static final String MODEL_FILE = "digit.tflite";
    private static final int IMAGE_WIDTH = 28;
    private static final int IMAGE_HEIGHT = 28;
    private static final int NUM_CLASSES = 10;

    private FingerPaintView fpvPaint;
    private TextView tvPrediction;
    private TextView tvProbability;
    private TextView tvTimeCost;
    private TextView tvTopThree;
    private Interpreter interpreter;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        fpvPaint = findViewById(R.id.fpvPaint);
        tvPrediction = findViewById(R.id.tvPrediction);
        tvProbability = findViewById(R.id.tvProbability);
        tvTimeCost = findViewById(R.id.tvTimeCost);
        tvTopThree = findViewById(R.id.tvTopThree);
        RadioGroup rgStroke = findViewById(R.id.rgStroke);
        Button btnDetect = findViewById(R.id.btnDetect);
        Button btnClear = findViewById(R.id.btnClear);

        try {
            interpreter = new Interpreter(loadModelFile());
        } catch (IOException e) {
            Toast.makeText(this, "Could not load model", Toast.LENGTH_LONG).show();
        }

        setStrokeWidth(24);

        rgStroke.setOnCheckedChangeListener((group, checkedId) -> {
            if (checkedId == R.id.rbThin) {
                setStrokeWidth(16);
            } else if (checkedId == R.id.rbMedium) {
                setStrokeWidth(24);
            } else if (checkedId == R.id.rbThick) {
                setStrokeWidth(32);
            }
        });

        btnDetect.setOnClickListener(view -> detect());

        btnClear.setOnClickListener(view -> {
            fpvPaint.clear();
            tvPrediction.setText(R.string.prediction);
            tvProbability.setText(R.string.probability);
            tvTimeCost.setText(R.string.time_cost);
            tvTopThree.setText(R.string.top_three);
        });
    }

    private MappedByteBuffer loadModelFile() throws IOException {
        AssetFileDescriptor fileDescriptor = getAssets().openFd(MODEL_FILE);
        FileInputStream inputStream = new FileInputStream(fileDescriptor.getFileDescriptor());
        FileChannel fileChannel = inputStream.getChannel();
        long startOffset = fileDescriptor.getStartOffset();
        long declaredLength = fileDescriptor.getDeclaredLength();
        return fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength);
    }

    private void setStrokeWidth(int dp) {
        float density = getResources().getDisplayMetrics().density;
        fpvPaint.getPen().setStrokeWidth(dp * density);
    }

    private void detect() {
        if (interpreter == null) {
            Toast.makeText(this, "Model not loaded", Toast.LENGTH_SHORT).show();
            return;
        }
        if (fpvPaint.getEmpty()) {
            Toast.makeText(this, "Please draw a digit first", Toast.LENGTH_SHORT).show();
            return;
        }

        long startTime = SystemClock.uptimeMillis();

        Bitmap bitmap = fpvPaint.exportToBitmap(IMAGE_WIDTH, IMAGE_HEIGHT);
        ByteBuffer pixels = convertBitmap(bitmap);
        float[][] result = new float[1][NUM_CLASSES];
        interpreter.run(pixels, result);

        long timeCost = SystemClock.uptimeMillis() - startTime;

        float[] probabilities = result[0].clone();
        int[] top = new int[3];
        for (int i = 0; i < 3; i++) {
            int maxIndex = 0;
            for (int j = 1; j < NUM_CLASSES; j++) {
                if (probabilities[j] > probabilities[maxIndex]) {
                    maxIndex = j;
                }
            }
            top[i] = maxIndex;
            probabilities[maxIndex] = -1;
        }

        tvPrediction.setText("Prediction: " + top[0]);
        tvProbability.setText(String.format("Probability: %.2f", result[0][top[0]]));
        tvTimeCost.setText("Time Cost: " + timeCost + " ms");
        tvTopThree.setText(String.format("Top 3: %d (%.2f), %d (%.2f), %d (%.2f)",
                top[0], result[0][top[0]],
                top[1], result[0][top[1]],
                top[2], result[0][top[2]]));
    }

    private ByteBuffer convertBitmap(Bitmap bitmap) {
        int[] pixels = new int[IMAGE_WIDTH * IMAGE_HEIGHT];
        bitmap.getPixels(pixels, 0, IMAGE_WIDTH, 0, 0, IMAGE_WIDTH, IMAGE_HEIGHT);

        ByteBuffer buffer = ByteBuffer.allocateDirect(4 * IMAGE_WIDTH * IMAGE_HEIGHT);
        buffer.order(ByteOrder.nativeOrder());

        for (int pixel : pixels) {
            if (pixel == -1) {
                buffer.putFloat(0f);
            } else {
                buffer.putFloat(1f);
            }
        }
        return buffer;
    }
}
