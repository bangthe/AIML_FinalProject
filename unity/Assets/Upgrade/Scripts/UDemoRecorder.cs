// UDemoRecorder.cs - 재생 화면(Game 뷰, 예측 라벨 포함)을 프레임마다 그림 파일로 저장한다.
// 데모 영상 뒤에 Unity 시각화를 붙이려고 만들었다 (Python 의 u8_make_demo.py --unity_frames 가 읽는다).
// 메뉴 Tools > Action Demo > Record Demo Frames 가 씬에 잠깐 붙였다가, 모든 클립을 한 번씩 재생하면 멈춘다.
using System.Collections;
using System.IO;
using UnityEngine;

public class UDemoRecorder : MonoBehaviour
{
    public string outFolder = "";        // 절대 경로
    public int fps = 30;
    public bool quitWhenDone = false;    // 명령줄에서 실행했을 때는 끝나면 에디터를 닫는다

    UActionPlayer player;
    int frame, lastClip, warmup = 5;
    bool done;

    IEnumerator Start()
    {
        player = FindFirstObjectByType<UActionPlayer>();
        if (player == null || string.IsNullOrEmpty(outFolder)) { Finish(); yield break; }
        Directory.CreateDirectory(outFolder);
        foreach (string f in Directory.GetFiles(outFolder, "*.jpg")) File.Delete(f);
        Time.captureFramerate = fps;      // 저장이 느려도 재생 시간이 프레임마다 정확히 1/fps 씩 흐른다
        player.autoNext = true;
        player.playing = false;           // 화면이 준비될 때까지 기다렸다가 첫 클립부터
        while (warmup-- > 0) yield return new WaitForEndOfFrame();
        player.SetClip(0);
        player.playing = true;
        lastClip = 0;

        while (!done)
        {
            yield return new WaitForEndOfFrame();
            if (player.clipIndex < lastClip) break;          // 마지막 클립이 끝나 처음으로 돌아왔다
            lastClip = player.clipIndex;
            Texture2D tex = ScreenCapture.CaptureScreenshotAsTexture();
            File.WriteAllBytes(Path.Combine(outFolder, $"c{player.clipIndex:00}_f{frame:00000}.jpg"), tex.EncodeToJPG(92));
            Destroy(tex);
            frame++;
        }
        Finish();
    }

    void Finish()
    {
        done = true;
        Time.captureFramerate = 0;
        Debug.Log($"[UDemoRecorder] {frame} frames -> {outFolder}");
#if UNITY_EDITOR
        if (quitWhenDone) UnityEditor.EditorApplication.Exit(0);
        else UnityEditor.EditorApplication.isPlaying = false;
#endif
    }
}
