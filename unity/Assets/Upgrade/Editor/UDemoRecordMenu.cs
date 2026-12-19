// UDemoRecordMenu.cs - 데모 씬을 재생하면서 화면을 프레임 그림으로 저장한다 (UDemoRecorder).
// 메뉴: Tools > Action Demo > Record Demo Frames
// 명령줄: Unity.exe -projectPath <UnityProject> -executeMethod UDemoRecordMenu.RecordFromCommandLine
// 저장 위치: <Python 프로젝트>/data/output/unity_frames  (씬은 저장하지 않는다)
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

public static class UDemoRecordMenu
{
    const string ScenePath = "Assets/Upgrade/Scenes/ActionDemo.unity";

    static string OutFolder()
    {
        string projectRoot = Path.GetDirectoryName(Application.dataPath);
        return Path.GetFullPath(Path.Combine(projectRoot, "../../AI_ML_Python_Final/final_project/data/output/unity_frames"));
    }

    [MenuItem("Tools/Action Demo/Record Demo Frames")]
    public static void Record() { Begin(false); }

    public static void RecordFromCommandLine() { EditorApplication.delayCall += () => Begin(true); }

    static void Begin(bool quit)
    {
        if (EditorApplication.isPlaying) return;
        EditorSceneManager.OpenScene(ScenePath);
        var go = new GameObject("UDemoRecorder (temporary)");
        var rec = go.AddComponent<UDemoRecorder>();
        rec.outFolder = OutFolder();
        rec.quitWhenDone = quit;
        EditorApplication.ExecuteMenuItem("Window/General/Game");      // 화면 캡처는 Game 뷰가 보여야 한다
        EditorApplication.isPlaying = true;
    }
}
