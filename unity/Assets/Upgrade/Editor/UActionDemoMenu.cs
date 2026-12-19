using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;

/// <summary>
/// 메뉴 Tools > Action Demo
///
///   Create Demo Scene                  : 카메라, 조명, 바닥, 재생기(UActionPlayer), 기본 캐릭터가 들어 있는 씬을 만든다
///   Use Selected Model As Character    : Project 창에서 고른 모델(FBX)로 캐릭터를 바꾼다
///                                        (리그를 Humanoid 로 바꾸고, 씬의 캐릭터를 교체하고, 재생기에 연결까지 한다)
///   Copy Prediction Files Into Project : Python 이 만든 CSV/JSON 을 Assets/StreamingAssets/ActionCSV 로 복사한다
///                                        (Python 폴더 없이 Unity 프로젝트만 옮겨도 재생되게)
/// </summary>
public static class UActionDemoMenu
{
    const string ScenePath = "Assets/Upgrade/Scenes/ActionDemo.unity";
    const string DefaultModel = "Assets/Ch03_nonPBR@T-Pose.fbx";        // 제공된 캐릭터
    const string GroundMaterial = "Assets/Upgrade/Materials/Ground.mat";
    const string CharacterRootName = "CharacterRoot";

    [MenuItem("Tools/Action Demo/Create Demo Scene")]
    public static void CreateDemoScene()
    {
        if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
        var scene = EditorSceneManager.NewScene(NewSceneSetup.DefaultGameObjects, NewSceneMode.Single);

        // 카메라: 영상의 카메라처럼 사람의 앞(-z 쪽)에서 바라본다
        Camera cam = Camera.main;
        // (화면 왼쪽 위의 예측 표시와 겹치지 않도록 조금 높은 곳에서 내려다본다)
        cam.transform.position = new Vector3(-0.65f, 2.1f, -4.3f);
        cam.transform.rotation = Quaternion.Euler(3.5f, 0f, 0f);
        cam.fieldOfView = 50f;
        cam.clearFlags = CameraClearFlags.SolidColor;
        cam.backgroundColor = new Color(0.16f, 0.18f, 0.22f);

        foreach (var light in FindInScene<Light>())
        {
            light.transform.rotation = Quaternion.Euler(45f, 25f, 0f);    // 카메라 쪽에서 비춘다
            light.shadows = LightShadows.Soft;
        }
        RenderSettings.ambientMode = AmbientMode.Flat;
        RenderSettings.ambientLight = new Color(0.45f, 0.45f, 0.48f);

        // 바닥
        GameObject ground = GameObject.CreatePrimitive(PrimitiveType.Plane);
        ground.name = "Ground";
        ground.transform.localScale = new Vector3(3f, 1f, 3f);            // 30 m x 30 m
        ground.GetComponent<Renderer>().sharedMaterial = GetGroundMaterial();

        // 재생기와 캐릭터
        var playerGo = new GameObject("ActionPlayer");
        var player = playerGo.AddComponent<UActionPlayer>();
        new GameObject(CharacterRootName);
        SetCharacter(player, DefaultModel);

        Directory.CreateDirectory(Path.GetDirectoryName(ScenePath));
        EditorSceneManager.SaveScene(scene, ScenePath);
        AssetDatabase.Refresh();
        Debug.Log($"[Action Demo] 씬을 만들었습니다: {ScenePath}  (Play 를 누르면 재생됩니다)");
    }

    [MenuItem("Tools/Action Demo/Use Selected Model As Character")]
    public static void UseSelectedModel()
    {
        string path = AssetDatabase.GetAssetPath(Selection.activeObject);
        if (string.IsNullOrEmpty(path) || !(AssetImporter.GetAtPath(path) is ModelImporter))
        {
            EditorUtility.DisplayDialog("Action Demo", "Project 창에서 캐릭터 모델 파일(FBX)을 하나 선택한 뒤 다시 실행하세요.", "OK");
            return;
        }
        var player = FindPlayer();
        if (player == null)
        {
            EditorUtility.DisplayDialog("Action Demo", "씬에 UActionPlayer 가 없습니다. 먼저 Tools > Action Demo > Create Demo Scene 을 실행하세요.", "OK");
            return;
        }
        if (SetCharacter(player, path))
            EditorSceneManager.MarkSceneDirty(player.gameObject.scene);
    }

    [MenuItem("Tools/Action Demo/Use Selected Model As Character", true)]
    static bool UseSelectedModelValidate()
    {
        return !Application.isPlaying;
    }

    /// <summary>모델을 Humanoid 로 맞추고, 씬의 캐릭터를 이 모델로 바꾼다.</summary>
    public static bool SetCharacter(UActionPlayer player, string modelPath)
    {
        var importer = AssetImporter.GetAtPath(modelPath) as ModelImporter;
        if (importer == null)
        {
            Debug.LogError($"[Action Demo] 모델이 아닙니다: {modelPath}");
            return false;
        }

        // 1) 리그: Humanoid (뼈 이름이 달라도 Unity 가 사람 뼈대로 대응시켜 준다)
        if (importer.animationType != ModelImporterAnimationType.Human)
        {
            importer.animationType = ModelImporterAnimationType.Human;
            importer.avatarSetup = ModelImporterAvatarSetup.CreateFromThisModel;
            importer.SaveAndReimport();
        }

        // 2) Mixamo FBX 는 텍스처가 파일 안에 들어 있다. 꺼내지 않으면 캐릭터가 흰색으로 보인다.
        //    이미 텍스처가 연결돼 있는 모델(제공된 캐릭터 등)은 건드리지 않는다
        var model = AssetDatabase.LoadAssetAtPath<GameObject>(modelPath);
        if (MissingTexture(model))
        {
            string textureDir = Path.Combine(Path.GetDirectoryName(modelPath), Path.GetFileNameWithoutExtension(modelPath) + "_Textures").Replace('\\', '/');
            try
            {
                if (importer.ExtractTextures(textureDir))
                {
                    AssetDatabase.Refresh();
                    AssetDatabase.ImportAsset(modelPath, ImportAssetOptions.ForceUpdate);     // 꺼낸 텍스처를 재질에 다시 연결
                    model = AssetDatabase.LoadAssetAtPath<GameObject>(modelPath);
                }
                if (AssetDatabase.IsValidFolder(textureDir) && AssetDatabase.FindAssets("", new[] { textureDir }).Length == 0)
                    AssetDatabase.DeleteAsset(textureDir);                // 꺼낼 텍스처가 없었으면 빈 폴더는 지운다
            }
            catch (System.Exception e)
            {
                Debug.LogWarning($"[Action Demo] 텍스처를 꺼내지 못했습니다 (재생에는 문제 없음): {e.Message}");
            }
        }

        GameObject root = GameObject.Find(CharacterRootName);
        if (root == null) root = new GameObject(CharacterRootName);

        // 3) 씬에 올리고 Humanoid 인지 확인
        var go = (GameObject)PrefabUtility.InstantiatePrefab(model, root.transform);
        var animator = go.GetComponent<Animator>();
        if (animator == null) animator = go.AddComponent<Animator>();
        if (animator.avatar == null || !animator.avatar.isHuman || !animator.avatar.isValid)
        {
            Object.DestroyImmediate(go);
            EditorUtility.DisplayDialog("Action Demo",
                $"'{Path.GetFileName(modelPath)}' 을 Humanoid 로 만들지 못했습니다.\n" +
                "사람 형태의 뼈대가 들어 있는 모델인지 확인하세요 (Mixamo 에서는 Format: FBX for Unity, Skin: With Skin, T-pose).", "OK");
            return false;
        }

        // 4) 예전 캐릭터를 지우고 새 캐릭터를 재생기에 연결
        for (int i = root.transform.childCount - 1; i >= 0; i--)
            if (root.transform.GetChild(i).gameObject != go)
                Object.DestroyImmediate(root.transform.GetChild(i).gameObject);
        go.transform.localPosition = Vector3.zero;
        go.transform.localRotation = Quaternion.identity;
        animator.applyRootMotion = false;
        animator.cullingMode = AnimatorCullingMode.AlwaysAnimate;
        player.character = animator;
        EditorUtility.SetDirty(player);
        Debug.Log($"[Action Demo] 캐릭터를 '{go.name}' 으로 바꿨습니다.");
        return true;
    }

    [MenuItem("Tools/Action Demo/Copy Prediction Files Into Project")]
    public static void CopyPredictionFiles()
    {
        var player = FindPlayer();
        string folder = player != null ? player.csvFolder : "../../AI_ML_Python_Final/final_project/data/output";
        string src = Path.IsPathRooted(folder) ? folder : Path.GetFullPath(Path.Combine(Path.GetDirectoryName(Application.dataPath), folder));
        if (!Directory.Exists(src))
        {
            EditorUtility.DisplayDialog("Action Demo", $"폴더가 없습니다:\n{src}", "OK");
            return;
        }
        string dst = Path.Combine(Application.streamingAssetsPath, "ActionCSV");
        Directory.CreateDirectory(dst);
        foreach (string old in Directory.GetFiles(dst))
            if (old.EndsWith(".csv") || old.EndsWith(".json")) File.Delete(old);

        int n = 0;
        foreach (string csv in Directory.GetFiles(src, "*.csv"))
        {
            using (var reader = new StreamReader(csv))
            {
                string head = reader.ReadLine();
                if (head == null || !head.StartsWith("frame")) continue;  // 키포인트 CSV 만
            }
            File.Copy(csv, Path.Combine(dst, Path.GetFileName(csv)), true);
            string json = Path.ChangeExtension(csv, ".json");
            if (File.Exists(json)) File.Copy(json, Path.Combine(dst, Path.GetFileName(json)), true);
            n++;
        }
        AssetDatabase.Refresh();
        Debug.Log($"[Action Demo] 클립 {n}개를 복사했습니다: {dst}");
    }

    /// <summary>모델의 재질 중에 텍스처가 없는 것이 있는가.</summary>
    static bool MissingTexture(GameObject model)
    {
        foreach (Renderer r in model.GetComponentsInChildren<Renderer>(true))
            foreach (Material m in r.sharedMaterials)
                if (m != null && m.HasProperty("_MainTex") && m.mainTexture == null) return true;
        return false;
    }

    /// <summary>열려 있는 씬에서 컴포넌트를 찾는다 (Unity 버전에 따라 이름이 바뀐 Find 함수들을 쓰지 않으려고).</summary>
    static T[] FindInScene<T>() where T : Component
    {
        var found = new System.Collections.Generic.List<T>();
        foreach (GameObject go in EditorSceneManager.GetActiveScene().GetRootGameObjects())
            found.AddRange(go.GetComponentsInChildren<T>(true));
        return found.ToArray();
    }

    static UActionPlayer FindPlayer()
    {
        var players = FindInScene<UActionPlayer>();
        return players.Length > 0 ? players[0] : null;
    }

    static Material GetGroundMaterial()
    {
        var mat = AssetDatabase.LoadAssetAtPath<Material>(GroundMaterial);
        if (mat != null) return mat;
        // 내장 렌더 파이프라인이면 Standard, URP 면 URP Lit
        Shader shader = GraphicsSettings.defaultRenderPipeline == null ? Shader.Find("Standard") : Shader.Find("Universal Render Pipeline/Lit");
        mat = new Material(shader) { color = new Color(0.32f, 0.34f, 0.38f) };
        if (mat.HasProperty("_Glossiness")) mat.SetFloat("_Glossiness", 0.1f);
        if (mat.HasProperty("_Smoothness")) mat.SetFloat("_Smoothness", 0.1f);
        Directory.CreateDirectory(Path.GetDirectoryName(GroundMaterial));
        AssetDatabase.CreateAsset(mat, GroundMaterial);
        return mat;
    }
}
