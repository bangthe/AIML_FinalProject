using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using UnityEngine;

/// <summary>
/// UActionPlayer - 예측 결과(CSV)를 캐릭터로 재생하고, 예측 라벨을 화면에 띄운다.
///
/// 제공된 BlazeDataExtraction(인스펙터 버튼으로 CSV 를 고르고 팔다리 방향만 돌림)은 수정하지 않고 새로 추가한 스크립트.
///
///   입력   : Python 의 u6_predict.py 가 저장한 data/output/이름_예측.csv (제공된 p4 와 같은 형식: frame, landmark, x, y, z, visibility)
///            같은 이름의 .json 이 있으면 예측 라벨·정답·확신도·이동 경로를 같이 읽는다 (없어도 재생은 된다)
///   캐릭터 : Humanoid 리그면 아무 캐릭터나 된다 (Mixamo 포함).
///            뼈 이름이나 뼈의 축 방향을 쓰지 않고, Animator.GetBoneTransform 으로 뼈를 찾은 뒤
///            "시작할 때의 자세(T-포즈)에서 각 뼈가 어느 쪽을 향하고 있었는가"를 직접 재서 쓴다.
///
/// 조작 : ← → 클립 바꾸기, Space 일시정지, R 처음부터, S 뼈대 표시, M 이동 켜기/끄기, T 카메라 기울기 보정 켜기/끄기
/// </summary>
public class UActionPlayer : MonoBehaviour
{
    [Header("캐릭터 (Humanoid 리그). 비워 두면 씬에서 찾는다")]
    public Animator character;

    [Header("데이터 폴더 (프로젝트 폴더 기준 상대 경로 또는 절대 경로). 없으면 StreamingAssets/ActionCSV")]
    public string csvFolder = "../../AI_ML_Python_Final/final_project/data/output";
    public int clipIndex = 0;

    [Header("재생")]
    public bool playing = true;
    public bool autoNext = true;                 // 끝나면 다음 클립으로 (끄면 같은 클립 반복)
    [Range(0.1f, 3f)] public float speed = 1f;
    public float holdSeconds = 1.0f;             // 클립이 끝난 뒤 멈춰 있는 시간
    [Range(1, 15)] public int smoothWindow = 5;  // 프레임마다 튀는 떨림을 줄이는 이동평균 (제공 코드와 같은 5)
    public bool applyRootMotion = true;          // 화면에서 추정한 이동 경로를 적용 (끄면 제자리)
    public bool correctCameraTilt = true;        // 카메라가 내려다봐서 생긴 기울기를 바로 세운다

    [Header("머리")]
    [Range(0f, 1f)] public float headWeight = 0.6f;   // 머리 방향을 얼마나 따라갈지 (얼굴 관절은 잘 흔들려서 다 따라가지 않는다)
    public float headPitchOffset = -10f;              // 고개 보정 [도]. 걷는 영상에서 코가 귀보다 9~18도 위로 나와서 그만큼 숙인다 (+ 면 고개를 든다)

    [Header("발")]
    public bool groundFeet = true;                    // 바닥에 닿은 발은 발바닥을 평평하게 둔다 (끄면 데이터의 발목 -> 발끝 방향 그대로)
    public float footLiftStart = 0.03f, footLiftFull = 0.10f;   // 발목이 낮은 쪽 발목보다 이만큼[m] 높아지는 동안 데이터의 발 각도를 서서히 따라간다
    public float maxToeUp = 10f;                      // 든 발의 발끝이 위로 들리는 각도의 한계 [도]

    [Header("입력 뼈대(모델이 보는 것)를 옆에 같이 그리기")]
    public bool showSkeleton = true;
    public Vector3 skeletonOffset = new Vector3(-1.3f, 0f, 0f);
    public float lineWidth = 0.025f;

    // ---------------------------------------------------------------- 데이터
    [Serializable]
    public class ClipMeta                        // u6_predict.py 의 export_unity_meta 가 쓰는 .json
    {
        public string clip = "";
        public float fps = 30f;
        public int n_frames;
        public string true_label = "";
        public string predicted = "";
        public float confidence;
        public string model = "";
        public string baseline_model = "";
        public string baseline_predicted = "";
        public float baseline_confidence;
        public string[] class_names;
        public float[] probabilities;
        public string skeleton_predicted = "";   // 1단계(뼈대 LSTM)만의 답. 2단계에서 바뀌었는지 보여 주려고
        public float skeleton_confidence;
        public float hand_value = -1f;           // 손 조각 CNN 이 본 "손에 물체를 들고 있을 확률" (없으면 -1)
        public float[] root_x;                   // 이동 경로 [m], 클립 평균이 0
        public float[] root_z;
        public float[] up_x;                     // 프레임마다 "진짜 위쪽"의 x, z 성분 (y = 1). 카메라가 내려다봐서 생긴 기울기
        public float[] up_z;
    }

    class Clip
    {
        public string file;
        public ClipMeta meta;
        public Vector3[][] frames;               // [프레임][33], Unity 좌표, 골반이 원점, 단위 m
        public float legLength;                  // 데이터에서의 다리 길이 (캐릭터 크기에 맞추는 기준)
    }

    const int N = 33;                            // MediaPipe Pose 관절 수
    // MediaPipe 관절 번호
    const int NOSE = 0, L_EAR = 7, R_EAR = 8, L_SHO = 11, R_SHO = 12, L_ELB = 13, R_ELB = 14, L_WRI = 15, R_WRI = 16,
              L_PINKY = 17, R_PINKY = 18, L_INDEX = 19, R_INDEX = 20, L_HIP = 23, R_HIP = 24, L_KNEE = 25, R_KNEE = 26,
              L_ANK = 27, R_ANK = 28, L_HEEL = 29, R_HEEL = 30, L_TOE = 31, R_TOE = 32;

    static readonly int[,] SkeletonLines =
    {
        {11, 12}, {11, 13}, {13, 15}, {12, 14}, {14, 16}, {11, 23}, {12, 24}, {23, 24},
        {23, 25}, {25, 27}, {24, 26}, {26, 28}, {27, 29}, {29, 31}, {27, 31}, {28, 30}, {30, 32}, {28, 32},
        {15, 17}, {15, 19}, {17, 19}, {16, 18}, {16, 20}, {18, 20}, {7, 8}, {0, 7}, {0, 8},
    };

    readonly List<Clip> clips = new List<Clip>();
    string loadedFolder = "";
    float time;                                  // 지금 클립에서 흐른 시간 [초]
    float hold;
    readonly Vector3[] pose = new Vector3[N];    // 지금 프레임의 관절 위치
    Vector3 lastRoot;                            // 지금 프레임의 이동 위치

    // ---------------------------------------------------------------- 캐릭터 (시작 자세에서 잰 값)
    class Limb                                   // 뼈 하나: "관절 a -> b 방향을 향하게 돌린다"
    {
        public Transform bone;
        public Quaternion restLocal;             // 시작 자세에서의 로컬 회전
        public Vector3 restDirLocal;             // 시작 자세에서 자식 뼈가 있던 방향 (이 뼈의 로컬 좌표)
        public int a, b, b2;                     // b2 >= 0 이면 b 와 b2 의 가운데를 향한다 (손)
        public int heel = -1;                    // 발 뼈면 뒤꿈치 관절 번호 (발바닥 방향을 뒤꿈치 -> 발끝으로 잰다)
        public float restPitch;                  // 발 뼈: 시작 자세에서 발목 -> 발끝 뼈가 수평에서 기운 각도 [도] (발바닥은 평평한 상태)
        public float length, restDrop;           // 발 뼈: 발목 -> 발끝 길이, 시작 자세에서 발끝이 발목보다 낮은 정도 [m]
    }

    class Core                                   // 몸통·머리 뼈: 좌표축 전체를 맞춘다
    {
        public Transform bone;
        public Quaternion rest;                  // 시작 자세에서의 월드 회전
    }

    readonly List<Limb> limbs = new List<Limb>();
    Core hips, spine, chest, upperChest, neck, head;
    Quaternion hipFrameRest, chestFrameRest;     // 시작 자세에서 캐릭터 몸통이 향한 방향
    Vector3 hipsOffsetRest;                      // 두 다리 관절의 가운데 -> Hips 뼈 (시작 자세, 월드)
    float charLegLength, charAnkleHeight;
    Animator boundCharacter;

    // 뼈대 표시
    readonly List<LineRenderer> lines = new List<LineRenderer>();
    Transform skeletonRoot;

    // ================================================================ 시작
    void Start()
    {
        LoadFolder();
        BindCharacter();
        BuildSkeleton();
        SetClip(clipIndex);
    }

    /// <summary>캐릭터를 바꿨을 때 다시 부른다 (에디터 메뉴가 부른다).</summary>
    public void BindCharacter()
    {
        if (character == null)
        {
            foreach (GameObject go in gameObject.scene.GetRootGameObjects())
                foreach (Animator a in go.GetComponentsInChildren<Animator>())
                    if (character == null && a.isHuman) character = a;
        }
        limbs.Clear();
        boundCharacter = null;
        if (character == null || !character.isHuman)
        {
            Debug.LogWarning("[UActionPlayer] Humanoid 캐릭터가 없습니다. 모델의 Rig > Animation Type 을 Humanoid 로 바꾸세요. " +
                             "(Tools > Action Demo > Use Selected Model As Character 가 자동으로 해 줍니다)");
            return;
        }

        Func<HumanBodyBones, Transform> B = character.GetBoneTransform;
        Transform lUL = B(HumanBodyBones.LeftUpperLeg), rUL = B(HumanBodyBones.RightUpperLeg);
        Transform lUA = B(HumanBodyBones.LeftUpperArm), rUA = B(HumanBodyBones.RightUpperArm);
        Transform lLL = B(HumanBodyBones.LeftLowerLeg), lFoot = B(HumanBodyBones.LeftFoot);

        // 몸통의 기준 방향: 오른쪽(왼다리 -> 오른다리), 위(다리 가운데 -> 어깨 가운데)
        Vector3 up = (lUA.position + rUA.position) / 2 - (lUL.position + rUL.position) / 2;
        hipFrameRest = Frame(rUL.position - lUL.position, up);
        chestFrameRest = Frame(rUA.position - lUA.position, up);

        hips = MakeCore(HumanBodyBones.Hips);
        spine = MakeCore(HumanBodyBones.Spine);
        chest = MakeCore(HumanBodyBones.Chest);
        upperChest = MakeCore(HumanBodyBones.UpperChest);
        neck = MakeCore(HumanBodyBones.Neck);
        head = MakeCore(HumanBodyBones.Head);
        hipsOffsetRest = hips.bone.position - (lUL.position + rUL.position) / 2;

        // 캐릭터 크기: 다리 길이와 발목 높이 (데이터의 다리 길이와 비율을 맞춘다)
        charLegLength = Vector3.Distance(lUL.position, lLL.position) + Vector3.Distance(lLL.position, lFoot.position);
        charAnkleHeight = lFoot.position.y - character.transform.position.y;

        // 팔다리. 부모가 먼저 오도록 적는다
        AddLimb(HumanBodyBones.LeftUpperArm, HumanBodyBones.LeftLowerArm, L_SHO, L_ELB);
        AddLimb(HumanBodyBones.LeftLowerArm, HumanBodyBones.LeftHand, L_ELB, L_WRI);
        AddLimb(HumanBodyBones.LeftHand, HumanBodyBones.LeftMiddleProximal, L_WRI, L_INDEX, L_PINKY);
        AddLimb(HumanBodyBones.RightUpperArm, HumanBodyBones.RightLowerArm, R_SHO, R_ELB);
        AddLimb(HumanBodyBones.RightLowerArm, HumanBodyBones.RightHand, R_ELB, R_WRI);
        AddLimb(HumanBodyBones.RightHand, HumanBodyBones.RightMiddleProximal, R_WRI, R_INDEX, R_PINKY);
        AddLimb(HumanBodyBones.LeftUpperLeg, HumanBodyBones.LeftLowerLeg, L_HIP, L_KNEE);
        AddLimb(HumanBodyBones.LeftLowerLeg, HumanBodyBones.LeftFoot, L_KNEE, L_ANK);
        AddLimb(HumanBodyBones.LeftFoot, HumanBodyBones.LeftToes, L_ANK, L_TOE, -1, L_HEEL);
        AddLimb(HumanBodyBones.RightUpperLeg, HumanBodyBones.RightLowerLeg, R_HIP, R_KNEE);
        AddLimb(HumanBodyBones.RightLowerLeg, HumanBodyBones.RightFoot, R_KNEE, R_ANK);
        AddLimb(HumanBodyBones.RightFoot, HumanBodyBones.RightToes, R_ANK, R_TOE, -1, R_HEEL);

        boundCharacter = character;
        Debug.Log($"[UActionPlayer] 캐릭터 '{character.name}' 연결: 팔다리 뼈 {limbs.Count}개, 다리 길이 {charLegLength:F2} m");
    }

    Core MakeCore(HumanBodyBones id)
    {
        Transform t = character.GetBoneTransform(id);
        return t == null ? null : new Core { bone = t, rest = t.rotation };
    }

    void AddLimb(HumanBodyBones id, HumanBodyBones childId, int a, int b, int b2 = -1, int heel = -1)
    {
        Transform bone = character.GetBoneTransform(id), child = character.GetBoneTransform(childId);
        if (bone == null || child == null) return;          // 발가락·손가락 뼈가 없는 캐릭터도 있다 -> 그 뼈만 건너뜀
        Vector3 dir = child.position - bone.position;
        if (dir.sqrMagnitude < 1e-8f) return;
        limbs.Add(new Limb
        {
            bone = bone, restLocal = bone.localRotation,
            restDirLocal = Quaternion.Inverse(bone.rotation) * dir.normalized, a = a, b = b, b2 = b2,
            heel = heel, restPitch = Mathf.Asin(Mathf.Clamp(dir.normalized.y, -1f, 1f)) * Mathf.Rad2Deg,
            length = dir.magnitude, restDrop = -dir.y,
        });
    }

    /// <summary>오른쪽 방향과 대략의 위쪽 방향으로 좌표축(회전)을 만든다.</summary>
    static Quaternion Frame(Vector3 right, Vector3 upHint)
    {
        Vector3 forward = Vector3.Cross(right, upHint).normalized;
        Vector3 up = Vector3.Cross(forward, right).normalized;
        return Quaternion.LookRotation(forward, up);
    }

    // ================================================================ 데이터 읽기
    void LoadFolder()
    {
        clips.Clear();
        string projectRoot = Path.GetDirectoryName(Application.dataPath);
        var candidates = new[]
        {
            Path.IsPathRooted(csvFolder) ? csvFolder : Path.GetFullPath(Path.Combine(projectRoot, csvFolder)),
            Path.Combine(Application.streamingAssetsPath, "ActionCSV"),
        };
        foreach (string dir in candidates)
        {
            if (!Directory.Exists(dir)) continue;
            string[] files = Directory.GetFiles(dir, "*.csv");
            Array.Sort(files, StringComparer.Ordinal);
            foreach (string f in files)
            {
                Clip c = LoadClip(f);
                if (c != null) clips.Add(c);
            }
            if (clips.Count > 0) { loadedFolder = dir; break; }
        }
        if (clips.Count == 0)
            Debug.LogWarning("[UActionPlayer] CSV 를 찾지 못했습니다. Python 에서 u6_predict.py 를 먼저 실행하거나 " +
                             "Assets/StreamingAssets/ActionCSV 에 CSV 를 넣으세요.");
        else
            Debug.Log($"[UActionPlayer] 클립 {clips.Count}개 읽음: {loadedFolder}");
    }

    Clip LoadClip(string path)
    {
        string[] rows = File.ReadAllLines(path);
        if (rows.Length < 2 || !rows[0].StartsWith("frame")) return null;      // 다른 CSV (예: demo_clips.csv) 는 건너뜀

        var frames = new List<Vector3[]>();
        var inv = CultureInfo.InvariantCulture;
        for (int i = 1; i < rows.Length; i++)
        {
            string[] v = rows[i].Split(',');
            if (v.Length < 5) continue;
            int f = int.Parse(v[0], inv), j = int.Parse(v[1], inv);
            if (j < 0 || j >= N) continue;
            while (frames.Count <= f) frames.Add(new Vector3[N]);
            // MediaPipe 월드 좌표(u1 이 y 를 위쪽으로 저장): x 오른쪽, y 위, z 카메라에서 멀어지는 쪽 = Unity 좌표와 같다
            frames[f][j] = new Vector3(float.Parse(v[2], inv), float.Parse(v[3], inv), float.Parse(v[4], inv));
        }
        if (frames.Count == 0) return null;

        var clip = new Clip { file = Path.GetFileNameWithoutExtension(path), frames = Smooth(frames, smoothWindow) };

        string json = Path.ChangeExtension(path, ".json");
        if (File.Exists(json))
            clip.meta = JsonUtility.FromJson<ClipMeta>(File.ReadAllText(json));
        else
        {
            // .json 이 없으면 파일 이름 "클립이름_예측.csv" 에서 예측 라벨만 얻는다
            int cut = clip.file.LastIndexOf('_');
            clip.meta = new ClipMeta
            {
                clip = cut > 0 ? clip.file.Substring(0, cut) : clip.file,
                predicted = cut > 0 ? clip.file.Substring(cut + 1) : "",
            };
        }
        if (clip.meta.fps <= 0) clip.meta.fps = 30f;

        // 데이터에서의 다리 길이 (프레임 평균)
        float sum = 0;
        foreach (var p in clip.frames)
            sum += Vector3.Distance(p[L_HIP], p[L_KNEE]) + Vector3.Distance(p[L_KNEE], p[L_ANK]);
        clip.legLength = Mathf.Max(sum / clip.frames.Length, 0.1f);
        return clip;
    }

    /// <summary>시간 방향 이동평균 (앞뒤 win/2 프레임).</summary>
    static Vector3[][] Smooth(List<Vector3[]> src, int win)
    {
        int T = src.Count, half = Mathf.Max(win, 1) / 2;
        var dst = new Vector3[T][];
        for (int t = 0; t < T; t++)
        {
            dst[t] = new Vector3[N];
            int lo = Mathf.Max(0, t - half), hi = Mathf.Min(T - 1, t + half);
            for (int j = 0; j < N; j++)
            {
                Vector3 s = Vector3.zero;
                for (int k = lo; k <= hi; k++) s += src[k][j];
                dst[t][j] = s / (hi - lo + 1);
            }
        }
        return dst;
    }

    public void SetClip(int index)
    {
        if (clips.Count == 0) return;
        clipIndex = (index % clips.Count + clips.Count) % clips.Count;
        time = 0;
        hold = 0;
    }

    /// <summary>지금 클립의 원하는 지점(0 = 처음, 1 = 끝)으로 옮긴다.</summary>
    public void Seek(float ratio)
    {
        if (clips.Count == 0) return;
        Clip c = clips[clipIndex];
        time = Mathf.Clamp01(ratio) * (c.frames.Length - 1) / c.meta.fps;
        hold = 0;
    }

    // ================================================================ 매 프레임
    void LateUpdate()
    {
        if (clips.Count == 0) return;
        if (character != boundCharacter) BindCharacter();      // 인스펙터에서 캐릭터를 바꿔 끼운 경우

        Clip c = clips[clipIndex];
        float duration = (c.frames.Length - 1) / c.meta.fps;
        if (playing)
        {
            if (time < duration) time = Mathf.Min(time + Time.deltaTime * speed, duration);
            else
            {
                hold += Time.deltaTime;
                if (hold >= holdSeconds) SetClip(autoNext ? clipIndex + 1 : clipIndex);
            }
        }

        // 지금 시각의 자세 (프레임 사이는 선형 보간)
        float ft = time * c.meta.fps;
        int f0 = Mathf.Clamp(Mathf.FloorToInt(ft), 0, c.frames.Length - 1), f1 = Mathf.Min(f0 + 1, c.frames.Length - 1);
        float w = ft - f0;
        for (int j = 0; j < N; j++) pose[j] = Vector3.Lerp(c.frames[f0][j], c.frames[f1][j], w);

        // 카메라 기울기 보정: 데이터에서의 "위쪽"이 Unity 의 위(y)가 되도록 모든 관절을 골반 중심으로 돌린다
        ClipMeta m = c.meta;
        if (correctCameraTilt && m.up_x != null && m.up_x.Length > f1 && m.up_z != null && m.up_z.Length > f1)
        {
            Vector3 up = new Vector3(Mathf.Lerp(m.up_x[f0], m.up_x[f1], w), 1f, Mathf.Lerp(m.up_z[f0], m.up_z[f1], w));
            Quaternion fix = Quaternion.FromToRotation(up, Vector3.up);
            for (int j = 0; j < N; j++) pose[j] = fix * pose[j];
        }

        // 이동 경로 [m]
        Vector3 root = Vector3.zero;
        if (applyRootMotion && c.meta.root_x != null && c.meta.root_x.Length > f1 && c.meta.root_z != null && c.meta.root_z.Length > f1)
            root = new Vector3(Mathf.Lerp(c.meta.root_x[f0], c.meta.root_x[f1], w), 0, Mathf.Lerp(c.meta.root_z[f0], c.meta.root_z[f1], w));

        lastRoot = root;
        if (boundCharacter != null) ApplyPose(c, root);
        UpdateSkeleton(root);
    }

    void ApplyPose(Clip c, Vector3 root)
    {
        float scale = charLegLength / c.legLength;             // 데이터의 사람 -> 캐릭터 크기
        Vector3 hipMid = (pose[L_HIP] + pose[R_HIP]) / 2, shoMid = (pose[L_SHO] + pose[R_SHO]) / 2;
        Vector3 torsoUp = (shoMid - hipMid).normalized;

        // ---- 몸통: 골반은 허리를 숙인 만큼의 절반만 따라가고, 가슴은 어깨 선을 따라간다
        Quaternion hipDelta = Frame(pose[R_HIP] - pose[L_HIP], (torsoUp + Vector3.up).normalized) * Quaternion.Inverse(hipFrameRest);
        Quaternion chestDelta = Frame(pose[R_SHO] - pose[L_SHO], torsoUp) * Quaternion.Inverse(chestFrameRest);
        hips.bone.rotation = hipDelta * hips.rest;
        if (spine != null) spine.bone.rotation = Quaternion.Slerp(hipDelta, chestDelta, 0.5f) * spine.rest;
        if (chest != null) chest.bone.rotation = chestDelta * chest.rest;
        if (upperChest != null) upperChest.bone.rotation = chestDelta * upperChest.rest;

        // ---- 머리: 두 귀의 가운데 -> 코 방향을 앞으로 본다.
        //      두 귀를 잇는 선은 쓰지 않는다 (옆모습에서는 가려진 쪽 귀의 위치가 부정확해서 고개가 옆으로 꺾인다)
        if (head != null)
        {
            Vector3 face = pose[NOSE] - (pose[L_EAR] + pose[R_EAR]) / 2;
            Vector3 faceRight = Vector3.Cross(torsoUp, face);
            if (faceRight.sqrMagnitude < 1e-8f) faceRight = pose[R_SHO] - pose[L_SHO];
            Quaternion look = Frame(faceRight, Vector3.Cross(face, faceRight)) * Quaternion.Euler(-headPitchOffset, 0, 0);
            Quaternion headDelta = Quaternion.Slerp(chestDelta, look * Quaternion.Inverse(chestFrameRest), headWeight);
            if (neck != null) neck.bone.rotation = Quaternion.Slerp(chestDelta, headDelta, 0.5f) * neck.rest;
            head.bone.rotation = headDelta * head.rest;
        }

        // ---- 팔다리: "부모가 돌아간 뒤 이 뼈가 향하고 있을 방향"을 "관절 a -> b 방향"으로 돌린다
        foreach (Limb l in limbs)
        {
            Vector3 to = l.b2 >= 0 ? (pose[l.b] + pose[l.b2]) / 2 : pose[l.b];
            Vector3 target = to - pose[l.a];
            if (l.heel >= 0 && groundFeet) continue;           // 발은 골반 위치를 정한 뒤 아래에서 따로 돌린다
            if (target.sqrMagnitude < 1e-8f) continue;
            Quaternion baseRot = l.bone.parent.rotation * l.restLocal;
            l.bone.rotation = Quaternion.FromToRotation(baseRot * l.restDirLocal, target.normalized) * baseRot;
        }

        // ---- 위치: 더 낮은 발목이 바닥 높이에 오도록 골반 높이를 정한다 (숙이거나 앉으면 내려간다)
        float hipAboveAnkle = hipMid.y - Mathf.Min(pose[L_ANK].y, pose[R_ANK].y);
        Vector3 origin = character.transform.parent != null ? character.transform.parent.position : transform.position;
        Vector3 legMid = origin + root * scale + Vector3.up * (charAnkleHeight + hipAboveAnkle * scale);
        hips.bone.position = legMid + hipDelta * hipsOffsetRest;

        // ---- 발: 캐릭터와 데이터의 다리 비율이 달라서 위 계산만으로는 발목이 바닥보다 조금 뜨거나 묻힌다.
        //      실제로 더 낮은 쪽 발목을 바닥 높이에 맞춘 뒤, 발마다 들린 높이에 맞춰 발바닥 방향을 정한다
        if (!groundFeet) return;
        float ankleY = character.transform.position.y + charAnkleHeight, low = float.MaxValue;
        foreach (Limb l in limbs) if (l.heel >= 0) low = Mathf.Min(low, l.bone.position.y);
        if (low == float.MaxValue) return;
        hips.bone.position += Vector3.up * (ankleY - low);
        foreach (Limb l in limbs)
        {
            if (l.heel < 0) continue;
            Quaternion baseRot = l.bone.parent.rotation * l.restLocal;
            l.bone.rotation = Quaternion.FromToRotation(baseRot * l.restDirLocal, FootDirection(l, l.bone.position.y - ankleY)) * baseRot;
        }
    }

    /// <summary>
    /// 발 뼈가 향할 방향. MediaPipe 의 발목·뒤꿈치·발끝은 깊이 오차가 커서, 서 있는 발도 발끝이 5 ~ 17도 들린 것으로 나온다.
    /// 또 캐릭터의 발 뼈(발목 -> 발끝)는 발바닥이 평평할 때 아래로 약 39도 기울어 있는데 데이터의 발목 -> 발끝은 그보다 훨씬 수평에 가깝다.
    /// 그래서 방향은 "뒤꿈치 -> 발끝"의 수평 성분에서 가져오고, 기울기는 발이 바닥에 있으면 0(평평), 들린 만큼만 데이터를 따라간다.
    /// lift = 이 발목이 바닥에 선 발목 높이보다 얼마나 높은가 [m]
    /// </summary>
    Vector3 FootDirection(Limb l, float lift)
    {
        Vector3 sole = pose[l.b] - pose[l.heel];                       // 발바닥 방향
        Vector3 heading = new Vector3(sole.x, 0f, sole.z);
        if (heading.sqrMagnitude < 1e-8f) return (pose[l.b] - pose[l.a]).normalized;
        heading.Normalize();
        float w = Mathf.SmoothStep(0f, 1f, Mathf.InverseLerp(footLiftStart, footLiftFull, lift));
        float solePitch = Mathf.Asin(Mathf.Clamp(sole.normalized.y, -1f, 1f)) * Mathf.Rad2Deg;
        float sin = Mathf.Sin((l.restPitch + Mathf.Clamp(solePitch, -60f, maxToeUp) * w) * Mathf.Deg2Rad);
        // 발끝이 바닥 아래로 내려가지 않게: 발목이 들린 높이(lift)만큼만 발끝을 더 내릴 수 있다
        sin = Mathf.Clamp(Mathf.Max(sin, -(l.restDrop + lift) / l.length), -1f, 1f);
        return heading * Mathf.Sqrt(1f - sin * sin) + Vector3.up * sin;
    }

    // ================================================================ 입력 뼈대 표시
    void BuildSkeleton()
    {
        skeletonRoot = new GameObject("InputSkeleton").transform;
        skeletonRoot.SetParent(transform, false);
        var mat = new Material(Shader.Find("Sprites/Default"));
        for (int i = 0; i < SkeletonLines.GetLength(0); i++)
        {
            var go = new GameObject($"line_{SkeletonLines[i, 0]}_{SkeletonLines[i, 1]}");
            go.transform.SetParent(skeletonRoot, false);
            var lr = go.AddComponent<LineRenderer>();
            lr.sharedMaterial = mat;
            lr.positionCount = 2;
            lr.useWorldSpace = true;
            lr.numCapVertices = 4;
            // 왼쪽 관절(홀수 번호)은 주황, 오른쪽은 파랑, 가운데는 흰색
            int a = SkeletonLines[i, 0], b = SkeletonLines[i, 1];
            Color col = (a % 2 == 1 && b % 2 == 1) ? new Color(1f, 0.6f, 0.1f) : (a % 2 == 0 && b % 2 == 0 && a != 0) ? new Color(0.2f, 0.6f, 1f) : Color.white;
            lr.startColor = lr.endColor = col;
            lines.Add(lr);
        }
    }

    void UpdateSkeleton(Vector3 root)
    {
        if (skeletonRoot == null) return;
        skeletonRoot.gameObject.SetActive(showSkeleton);
        if (!showSkeleton) return;
        float floor = Mathf.Min(Mathf.Min(pose[L_HEEL].y, pose[R_HEEL].y), Mathf.Min(pose[L_TOE].y, pose[R_TOE].y));
        Vector3 origin = transform.position + skeletonOffset + root + Vector3.up * -floor;
        for (int i = 0; i < lines.Count; i++)
        {
            lines[i].startWidth = lines[i].endWidth = lineWidth;
            lines[i].SetPosition(0, origin + pose[SkeletonLines[i, 0]]);
            lines[i].SetPosition(1, origin + pose[SkeletonLines[i, 1]]);
        }
    }

    // ================================================================ 화면 표시와 키 입력
    GUIStyle big, normal, small;
    Texture2D white;

    void OnGUI()
    {
        HandleKeys();
        if (clips.Count == 0)
        {
            GUI.Label(new Rect(20, 20, 900, 60), "CSV 가 없습니다. Python 에서 u6_predict.py 를 먼저 실행하세요.");
            return;
        }
        float k = Screen.height / 720f;                         // 화면 크기에 맞춰 글자 크기를 바꾼다
        if (big == null)
        {
            big = new GUIStyle(GUI.skin.label) { fontStyle = FontStyle.Bold };
            normal = new GUIStyle(GUI.skin.label);
            small = new GUIStyle(GUI.skin.label);
            white = Texture2D.whiteTexture;
        }
        big.fontSize = Mathf.RoundToInt(26 * k);
        normal.fontSize = Mathf.RoundToInt(20 * k);
        small.fontSize = Mathf.RoundToInt(14 * k);

        ClipMeta m = clips[clipIndex].meta;
        bool known = !string.IsNullOrEmpty(m.true_label);
        Color good = new Color(0.3f, 1f, 0.4f), bad = new Color(1f, 0.35f, 0.3f);

        float x = 24 * k, y = 18 * k, wBox = 600 * k;
        GUI.color = new Color(0, 0, 0, 0.55f);
        bool twoStage = !string.IsNullOrEmpty(m.skeleton_predicted);
        GUI.DrawTexture(new Rect(x - 12 * k, y - 8 * k, wBox, (known ? 196 : 160) * k + (twoStage ? 52 : 0) * k + Bars(m) * 24 * k), white);

        GUI.color = !known ? Color.white : (m.predicted == m.true_label ? good : bad);
        GUI.Label(new Rect(x, y, wBox, 40 * k), $"Predicted: {m.predicted}  ({m.confidence:F2})", big);
        y += 42 * k;
        GUI.color = Color.white;
        if (known)
        {
            GUI.Label(new Rect(x, y, wBox, 30 * k), $"True: {m.true_label}" + (m.predicted == m.true_label ? "" : "   WRONG"), normal);
            y += 30 * k;
        }
        if (twoStage)
        {
            // 최종 예측이 어떻게 나왔는가: 1단계 뼈대만 본 답, 2단계 손 주변 영상에서 본 값
            bool changed = m.skeleton_predicted != m.predicted;
            GUI.color = !known ? Color.white : (m.skeleton_predicted == m.true_label ? good : bad);
            GUI.Label(new Rect(x, y, wBox, 24 * k), $"  1) skeleton only (LSTM): {m.skeleton_predicted}  ({m.skeleton_confidence:F2})", small);
            y += 22 * k;
            GUI.color = changed ? new Color(1f, 0.85f, 0.2f) : Color.white;
            string hand = m.hand_value < 0 ? "n/a" : $"{m.hand_value:F2}" + (changed ? "   -> answer changed" : "");
            GUI.Label(new Rect(x, y, wBox, 24 * k), $"  2) hand crop (CNN), holding something: {hand}", small);
            y += 30 * k;
            GUI.color = Color.white;
        }
        if (!string.IsNullOrEmpty(m.baseline_predicted))
        {
            GUI.color = !known ? Color.white : (m.baseline_predicted == m.true_label ? good : bad);
            GUI.Label(new Rect(x, y, wBox, 30 * k), $"Default code: {m.baseline_predicted}  ({m.baseline_confidence:F2})", normal);
            y += 34 * k;
        }

        // 클래스별 확률 막대
        for (int i = 0; i < Bars(m); i++)
        {
            GUI.color = new Color(1, 1, 1, 0.25f);
            GUI.DrawTexture(new Rect(x + 250 * k, y + 5 * k, 240 * k, 12 * k), white);
            GUI.color = m.class_names[i] == m.predicted ? new Color(1f, 0.85f, 0.2f) : new Color(0.7f, 0.7f, 0.7f);
            GUI.DrawTexture(new Rect(x + 250 * k, y + 5 * k, 240 * k * Mathf.Clamp01(m.probabilities[i]), 12 * k), white);
            GUI.color = Color.white;
            GUI.Label(new Rect(x, y, 250 * k, 24 * k), m.class_names[i], small);
            GUI.Label(new Rect(x + 496 * k, y, 60 * k, 24 * k), m.probabilities[i].ToString("F2"), small);
            y += 24 * k;
        }

        Clip c = clips[clipIndex];
        int frame = Mathf.Min(Mathf.RoundToInt(time * m.fps), c.frames.Length - 1);
        GUI.Label(new Rect(x, y + 6 * k, wBox, 24 * k), $"{m.clip}   [{clipIndex + 1}/{clips.Count}]   frame {frame + 1}/{c.frames.Length}", small);
        GUI.Label(new Rect(x, y + 28 * k, wBox, 24 * k), "← →  clip    Space  pause    R  restart    S  skeleton    M  movement    T  tilt fix    G  flat feet", small);

        if (showSkeleton)
        {
            Camera cam = Camera.main;
            if (cam != null)
            {
                // 뼈대의 발밑에 설명을 붙인다
                Vector3 feet = transform.position + skeletonOffset + (pose[L_ANK] + pose[R_ANK]) / 2 + lastRoot;
                Vector3 s = cam.WorldToScreenPoint(new Vector3(feet.x, transform.position.y - 0.12f, feet.z));
                if (s.z > 0) GUI.Label(new Rect(s.x - 90 * k, Screen.height - s.y, 300 * k, 24 * k), "model input (33 keypoints)", small);
            }
        }
    }

    static int Bars(ClipMeta m)
    {
        return m.class_names != null && m.probabilities != null ? Mathf.Min(m.class_names.Length, m.probabilities.Length) : 0;
    }

    void HandleKeys()
    {
        Event e = Event.current;                                // Input Manager / Input System 어느 쪽 설정에서도 동작한다
        if (e.type != EventType.KeyDown) return;
        switch (e.keyCode)
        {
            case KeyCode.RightArrow: SetClip(clipIndex + 1); break;
            case KeyCode.LeftArrow: SetClip(clipIndex - 1); break;
            case KeyCode.Space: playing = !playing; break;
            case KeyCode.R: SetClip(clipIndex); break;
            case KeyCode.S: showSkeleton = !showSkeleton; break;
            case KeyCode.M: applyRootMotion = !applyRootMotion; break;
            case KeyCode.T: correctCameraTilt = !correctCameraTilt; break;
            case KeyCode.G: groundFeet = !groundFeet; break;
            default: return;
        }
        e.Use();
    }
}
