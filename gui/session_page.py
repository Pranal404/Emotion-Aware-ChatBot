"""
Live journal-session page for the desktop GUI.

This module owns the chat UI, webcam preview, text/voice input controls, and
session lifecycle buttons. Keep formatting-only code in summary_format.py.
"""

import threading
import tkinter

import cv2
from PIL import Image, ImageTk
import customtkinter as ctk

from JournalSession import JournalSession
from gui.summary_format import FormatFinalResult
from gui.theme import (
    FinishButtonStyle,
    HeaderButtonSize,
    JournalButtonStyle,
    PrimaryButtonStyle,
    QuietButtonStyle,
    StartButtonStyle,
    Theme,
)


class SessionPage(ctk.CTkFrame):
    """
    Live journaling page.
    """

    def __init__(self, App):
        super().__init__(App, fg_color=Theme["app_bg"])

        self.App = App
        self.Session = None
        self.PreviewImage = None
        self.PreviewPhoto = None
        self.IsBusy = False
        self.PreviewLoopStarted = False
        self.PreviewAfterId = None

        self.ModeVar = ctk.StringVar(value="text")
        self.ReflectionVar = ctk.StringVar(value="General")
        self.VoiceOutputVar = ctk.IntVar(value=0)
        self.LiveEvaluationVar = ctk.IntVar(value=0)
        self.LiveFeedbackAsked = False

        self.ResultFont = ctk.CTkFont(
            family="Verdana",
            size=18
        )

        # self.mic_img =  ctk.CTkImage(file="gui/resources/mic-microphone-icon.png")

        self.BuildLayout()
        self.SetInputEnabled(False)

        self.bind("<Configure>", self.OnResize)

    def OnEnterPressed(self, Event):
        """
        Submit on Enter unless Shift is held.
        """
        self.SubmitTypedAnswer()
        return "break"

    def BuildLayout(self):
        """
        Build the page widgets.
        """

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        Header = ctk.CTkFrame(self, corner_radius=0, fg_color=Theme["header_bg"])
        Header.grid(row=0, column=0, sticky="ew")
        Header.grid_columnconfigure(0, weight=1)

        Title = ctk.CTkLabel(
            Header,
            text="Journal.AI",
            font=ctk.CTkFont(
                family="SF Pro Display",
                size=28,
                weight="bold"
            ),
            text_color=Theme["button_text"],
        )
        Title.grid(row=0, column=0, padx=20, pady=14, sticky="w")

        Controls = ctk.CTkFrame(Header, fg_color="transparent")
        Controls.grid(row=0, column=1, padx=20, pady=12, sticky="e")

        self.ReflectionControl = ctk.CTkSegmentedButton(
            Controls,
            values=["Study", "Work", "General"],
            variable=self.ReflectionVar,
            width=214,
            height=32,
            fg_color=Theme["panel_alt"],
            selected_color=Theme["accent"],
            selected_hover_color=Theme["button_hover"],
            unselected_color=Theme["panel_alt"],
            unselected_hover_color=Theme["calendar_empty_hover"],
            text_color=Theme["ink"],
            font=ctk.CTkFont(family="Verdana", size=13, weight="bold"),
        )
        self.ReflectionControl.grid(row=0, column=0, padx=(0, 8))

        # Buttons for input controls --> Text, voice or hybrid

        self.ModeControl = ctk.CTkSegmentedButton(
            Controls,
            values=["text", "voice", "hybrid"],
            variable=self.ModeVar,
            width=194,
            height=32,
            fg_color=Theme["panel_alt"],
            selected_color=Theme["accent"],
            selected_hover_color=Theme["button_hover"],
            unselected_color=Theme["panel_alt"],
            unselected_hover_color=Theme["calendar_empty_hover"],
            text_color=Theme["ink"],
            font=ctk.CTkFont(family="Verdana", size=13, weight="bold"),
        )
        self.ModeControl.grid(row=0, column=1, padx=(0, 8))

        # Voice option

        self.VoiceSwitch = ctk.CTkSwitch(
            Controls,
            text="Speak",
            variable=self.VoiceOutputVar,
            text_color=Theme["button_text"],
            button_color=Theme["button_text"],
            button_hover_color=Theme["panel_alt"],
            progress_color=Theme["accent"],
            font=ctk.CTkFont(family="Verdana", size=13, weight="bold"),
        )
        self.VoiceSwitch.grid(row=0, column=2, padx=(0, 8))

        # Start session button

        self.StartButton = ctk.CTkButton(
            Controls,
            text="Start session",
            **HeaderButtonSize,
            command=self.StartSession,
            **StartButtonStyle,
        )
        self.StartButton.grid(row=0, column=3, padx=(0, 8))

        self.FinishButton = ctk.CTkButton(
            Controls,
            text="Finish session",
            **HeaderButtonSize,
            command=self.FinishSession,
            state="disabled",
            **FinishButtonStyle,
        )
        self.FinishButton.grid(row=0, column=4, padx=(0, 8))

        self.HistoryButton = ctk.CTkButton(
            Controls,
            text="View journal",
            **HeaderButtonSize,
            command=self.App.ShowHistoryPage,
            **JournalButtonStyle,
        )
        self.HistoryButton.grid(row=0, column=5)

        Main = ctk.CTkFrame(self, corner_radius=0, fg_color=Theme["app_bg"])
        Main.grid(row=1, column=0, sticky="nsew")
        Main.grid_columnconfigure(0, weight=5)
        Main.grid_columnconfigure(1, weight=2)
        Main.grid_rowconfigure(0, weight=1)

        ChatArea = ctk.CTkFrame(
            Main,
            fg_color=Theme["panel_bg"],
            corner_radius=18,
            border_color=Theme["border"],
            border_width=1,
        )

        ChatArea.grid(row=0, column=0, padx=(18, 9), pady=18, sticky="nsew")
        ChatArea.grid_columnconfigure(0, weight=1)
        ChatArea.grid_rowconfigure(0, weight=1)

        self.ChatScroll = ctk.CTkScrollableFrame(
            ChatArea,
            fg_color=Theme["input_bg"],
            corner_radius=14,
        )
        self.ChatScroll.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")
        self.ChatScroll.grid_columnconfigure(0, weight=1)

        # InputArea = ctk.CTkFrame(ChatArea, fg_color="transparent")
        InputArea = ctk.CTkFrame(
            ChatArea,
            fg_color="transparent",
            corner_radius=28,
            height=90
        )
        InputArea.grid(row=1, column=0, padx=10, pady=(0, 10), sticky="ew")
        InputArea.grid_columnconfigure(0, weight=1)

        # self.AnswerBox = ctk.CTkTextbox(
        #     InputArea,
        #     height=76,
        #     wrap="word",
        #     font=ctk.CTkFont(size=18),
        #     fg_color=Theme["input_bg"],
        #     text_color=Theme["ink"],
        # )
        self.AnswerBox = ctk.CTkTextbox(
            InputArea,
            height=76,
            wrap="word",
            font=ctk.CTkFont(size=16),
            fg_color=Theme["input_bg"],
            border_color=Theme["border"],
            border_width=1,
            corner_radius=12,
            text_color=Theme["ink"],
        )
        self.AnswerBox.grid(row=0, column=0, padx=(0, 10), sticky="ew")

        # Makes it so that pressing return button will submit the user's answers in the textbox
        self.AnswerBox.bind("<Return>", self.OnEnterPressed)
        self.AnswerBox.bind("<Shift-Return>", lambda Event: None)

        ButtonColumn = ctk.CTkFrame(InputArea, fg_color="transparent")
        ButtonColumn.grid(row=0, column=1, sticky="ns")

        # Button next to answering box for mic

        self.MicButton = ctk.CTkButton(
            ButtonColumn,
            text="●",
            width=104,
            height=32,
            command=self.RecordVoice,
            **QuietButtonStyle,
            font=ctk.CTkFont(size=18, weight="bold"),
        )
        self.MicButton.grid(row=0, column=0, pady=(0, 8))

        # Button next to answering box for submit

        self.SubmitButton = ctk.CTkButton(
            ButtonColumn,
            text="➤",
            width=104,
            height=44,
            corner_radius=12,
            fg_color=Theme["button"],
            hover_color=Theme["button_hover"],
            text_color=Theme["button_text"],
            command=self.SubmitTypedAnswer,
            font=ctk.CTkFont(size=22, weight="bold"),
        )

        self.SubmitButton.grid(row=1, column=0)

        Side = ctk.CTkFrame(
            Main,
            fg_color=Theme["panel_bg"],
            corner_radius=18,
            border_color=Theme["border"],
            border_width=1,
        )
        Side.grid(row=0, column=1, padx=(9, 18), pady=18, sticky="nsew")
        Side.grid_columnconfigure(0, weight=1)

        PreviewFrame = ctk.CTkFrame(
            Side,
            width=360,
            height=240,
            fg_color=Theme["input_bg"],
            corner_radius=14,
        )
        PreviewFrame.grid(row=0, column=0, padx=14, pady=(14, 10), sticky="ew")
        PreviewFrame.grid_columnconfigure(0, weight=1)
        PreviewFrame.grid_rowconfigure(0, weight=1)
        PreviewFrame.grid_propagate(False)

        self.PreviewLabel = tkinter.Label(
            PreviewFrame,
            text="Webcam preview will appear after starting.",
            bg=Theme["input_bg"],
            fg=Theme["muted_ink"],
            font=("Verdana", 15),
            bd=0,
            highlightthickness=0,
            wraplength=320,
        )
        self.PreviewLabel.grid(row=0, column=0, sticky="nsew")

        InfoPanel = ctk.CTkFrame(Side, fg_color=Theme["panel_alt"], corner_radius=12)
        InfoPanel.grid(row=1, column=0, padx=14, pady=(0, 8), sticky="ew")
        InfoPanel.grid_columnconfigure(0, weight=1)

        InfoFont = ctk.CTkFont(size=14)

        self.StatusLabel = ctk.CTkLabel(InfoPanel, text="Status: Ready", anchor="w", text_color=Theme["ink"], font=InfoFont)
        self.StatusLabel.grid(row=0, column=0, padx=12, pady=(10, 2), sticky="ew")

        self.ProgressLabel = ctk.CTkLabel(InfoPanel, text="Entry: -", anchor="w", text_color=Theme["muted_ink"], font=InfoFont)
        self.ProgressLabel.grid(row=1, column=0, padx=12, pady=2, sticky="ew")

        self.EmotionLabel = ctk.CTkLabel(InfoPanel, text="Emotion: -", anchor="w", text_color=Theme["muted_ink"], font=InfoFont)
        self.EmotionLabel.grid(row=2, column=0, padx=12, pady=2, sticky="ew")

        self.FaceLabel = ctk.CTkLabel(InfoPanel, text="Face detected: -", anchor="w", text_color=Theme["muted_ink"], font=InfoFont)
        self.FaceLabel.grid(row=3, column=0, padx=12, pady=(2, 10), sticky="ew")

        self.LiveEvaluationSwitch = ctk.CTkSwitch(
            Side,
            text="Evaluate LLM",
            variable=self.LiveEvaluationVar,
            text_color=Theme["ink"],
            button_color=Theme["button"],
            button_hover_color=Theme["button_hover"],
            progress_color=Theme["accent"],
            font=ctk.CTkFont(size=14, weight="bold"),
        )
        self.LiveEvaluationSwitch.grid(row=2, column=0, padx=14, pady=(0, 4), sticky="w")

        self.ResultTitleFont = ctk.CTkFont(
            family="SF Pro Display",
            size=18,
            weight="bold"
        )

        self.ResultTitle = ctk.CTkLabel(
            Side,
            text="Session result",
            font=self.ResultTitleFont,
            anchor="w",
            text_color=Theme["ink"],
        )

        self.ResultTitle.grid(row=3, column=0, padx=14, pady=(14, 4), sticky="ew")

        self.ResultBox = ctk.CTkTextbox(
            Side,
            height=265,
            wrap="word",
            fg_color=Theme["input_bg"],
            text_color=Theme["ink"],
            border_color=Theme["border"],
            border_width=1,
            corner_radius=12,
            font=self.ResultFont,
        )
        self.ResultBox.grid(row=4, column=0, padx=14, pady=(0, 14), sticky="nsew")
        Side.grid_rowconfigure(4, weight=1)
        self.SetResultText("Results will appear here after the session ends.")

        self.AddMessage(
            "Assistant",
            "Start a session when you are ready. Write freely about your day, and type finish when the entry feels complete.",
        )

    def OnResize(self, Event):
        """
        Dynamically resize existing chat bubbles when the window changes size.
        """

        WrapLength = max(int(self.winfo_width() * 0.40), 360)
        for Bubble in self.ChatScroll.winfo_children():
            for Widget in Bubble.winfo_children():
                if isinstance(Widget, (ctk.CTkLabel, tkinter.Label)):
                    Widget.configure(wraplength=WrapLength)
        # Scale title font
        NewSize = max(16, min(20, int(self.winfo_width() / 90)))
        self.ResultTitleFont.configure(size=NewSize)

        ResultFontSize = max(14, min(18, int(self.winfo_width() / 100)))
        self.ResultFont.configure(size=ResultFontSize)

    def SetInputEnabled(self, Enabled):
        """
        Enable or disable answer controls.
        """

        State = "normal" if Enabled else "disabled"
        self.AnswerBox.configure(state=State)
        self.SubmitButton.configure(state=State)

        MicState = State
        CurrentMode = self.Session.InputMode if self.Session else self.ModeVar.get()
        if Enabled and CurrentMode == "text":
            MicState = "disabled"
        self.MicButton.configure(state=MicState)

    def SetBusy(self, Busy, Message=None):
        """
        Toggle busy state for long-running work.
        """

        self.IsBusy = Busy
        if Message:
            self.StatusLabel.configure(text=f"Status: {Message}")

        if Busy:
            self.SetInputEnabled(False)
            self.StartButton.configure(state="disabled")
            self.FinishButton.configure(state="disabled")
        else:
            SessionRunning = self.Session is not None and not self.Session.Finished
            self.StartButton.configure(state="disabled" if SessionRunning else "normal")
            self.FinishButton.configure(state="normal" if SessionRunning else "disabled")
            if SessionRunning:
                self.SetInputEnabled(True)

    def AddMessage(self, Role, Text):
        """
        Add one message bubble to the scrollable chat.
        """

        Row = len(self.ChatScroll.winfo_children())
        IsUser = Role.lower() == "you"

        BubbleColor = Theme["user_bubble"] if IsUser else Theme["assistant_bubble"]
        TextColor = Theme["ink"]
        Sticky = "e" if IsUser else "w"

        Bubble = ctk.CTkFrame(self.ChatScroll, fg_color=BubbleColor, corner_radius=14)
        Bubble.grid(row=Row, column=0, padx=12, pady=8, sticky=Sticky)
        Bubble.grid_columnconfigure(0, weight=1)

        Bubble.configure(width=min(int(self.winfo_width() * 0.55), 700))

        # Format the message shown in the chat
        # Changed the wrapping to make it responsive

        Label = tkinter.Label(
            Bubble,
            text=f"{Text}",
            wraplength=600,
            justify="left",
            fg=TextColor,
            bg=BubbleColor,
            font=("Verdana", 15),
            anchor="w",
            bd=0,
            highlightthickness=0,
        )
        Label.grid(row=0, column=0, padx=16, pady=14, sticky="w")

        self.after(50, self.ScrollChatToBottom)

    def ClearChat(self):
        """
        Remove all chat bubbles from the chat area.
        """

        for Widget in self.ChatScroll.winfo_children():
            Widget.destroy()

    def ScrollChatToBottom(self):
        """
        Move the chat scroll area to the latest message.
        """

        Canvas = getattr(self.ChatScroll, "_parent_canvas", None)
        if Canvas is not None:
            Canvas.yview_moveto(1.0)

    def SetPreviewPlaceholder(self, Text):
        """
        Clear the webcam image while keeping the old Tk image alive during detach.
        """

        OldPhoto = self.PreviewPhoto
        self.PreviewLabel.configure(image="", text=Text)
        self.PreviewImage = None
        self.PreviewPhoto = None
        return OldPhoto

    def SetPreviewFrame(self, Frame):
        """
        Replace the webcam preview image without briefly deleting the active image.
        """

        Frame = cv2.cvtColor(Frame, cv2.COLOR_BGR2RGB)
        ImageObject = Image.fromarray(Frame).resize((360, 240))
        NewPreviewPhoto = ImageTk.PhotoImage(ImageObject)
        self.PreviewLabel.configure(image=NewPreviewPhoto, text="")
        self.PreviewImage = ImageObject
        self.PreviewPhoto = NewPreviewPhoto

    def StartSession(self):
        """
        Start a new journal session in a background thread.
        """
        self.ClearChat()

        if self.IsBusy:
            return

        OldSession = self.Session
        self.Session = None
        if OldSession is not None:
            OldSession.Stop()

        self.SetResultText("Results will appear here after the session ends.")
        self.StartButton.configure(text="Start session")
        self.ReflectionControl.configure(state="disabled")
        self.ModeControl.configure(state="disabled")
        self.VoiceSwitch.configure(state="disabled")
        self.LiveEvaluationSwitch.configure(state="disabled")
        self.SetBusy(True, "Starting models and webcam")

        InputMode = self.ModeVar.get()
        VoiceOutput = bool(self.VoiceOutputVar.get())
        ReflectionMode = self.ReflectionVar.get()
        LiveEvaluationEnabled = bool(self.LiveEvaluationVar.get())
        self.LiveFeedbackAsked = False

        self.StopPreviewLoop()
        self.SetPreviewPlaceholder("Starting webcam preview...")

        def Worker():
            try:
                Session = JournalSession(
                    InputMode=InputMode,
                    VoiceOutput=VoiceOutput,
                    WebcamDisplay=False,
                    ReflectionMode=ReflectionMode,
                    LiveEvaluationEnabled=LiveEvaluationEnabled,
                )
                Event = Session.Start()
                self.after(0, lambda: self.OnSessionStarted(Session, Event))
            except Exception as Error:
                Message = str(Error)
                self.after(0, lambda: self.OnBackgroundError(Message))

        threading.Thread(target=Worker, daemon=True).start()

    def OnSessionStarted(self, Session, Event):
        """
        Attach the started session to the GUI.
        """

        self.Session = Session

        self.FinishButton.configure(state="normal")
        self.SetBusy(False, "Session running")
        self.AddMessage("Assistant", "Session started. Webcam emotion tracking is active.")
        self.HandleSessionEvent(Event)

        # Start webcam preview
        self.StopPreviewLoop()
        self.PreviewLoopStarted = True
        self.SetPreviewPlaceholder("Waiting for webcam frame...")
        self.UpdatePreview()

    def SubmitTypedAnswer(self):
        """
        Submit the text currently in the answer box.
        """

        Text = self.AnswerBox.get("1.0", "end").strip()
        self.SubmitAnswer(Text, "text")

    def SubmitAnswer(self, Text, Modality):
        """
        Submit one answer in a background thread.
        """

        if self.IsBusy or not self.Session:
            return

        Text = (Text or "").strip()
        if not Text:
            self.StatusLabel.configure(text="Status: Type an answer first")
            return

        self.AnswerBox.delete("1.0", "end")
        self.AddMessage("You", Text)
        self.SetBusy(True, "Processing answer")

        def Worker():
            try:
                Result = self.Session.SubmitAnswer(Text, Modality)
                self.after(0, lambda: self.OnTurnProcessed(Result))
            except Exception as Error:
                Message = str(Error)
                self.after(0, lambda: self.OnBackgroundError(Message))

        threading.Thread(target=Worker, daemon=True).start()

    def RecordVoice(self):
        """
        Record speech, transcribe it, and submit the transcript.
        """

        if self.IsBusy or not self.Session:
            return

        self.SetBusy(True, "Recording voice answer")

        def Worker():
            try:
                Transcript = self.Session.RecordVoiceAnswer()
                self.after(0, lambda: self.OnVoiceTranscript(Transcript))
            except Exception as Error:
                Message = str(Error)
                self.after(0, lambda: self.OnBackgroundError(Message))

        threading.Thread(target=Worker, daemon=True).start()

    def OnVoiceTranscript(self, Transcript):
        """
        Handle speech-to-text output from the voice engine.
        """

        Transcript = (Transcript or "").strip()
        if not Transcript:
            self.SetBusy(False, "Voice transcription failed")
            return

        self.SetBusy(False, "Voice transcript ready")
        self.SubmitAnswer(Transcript, "voice")

    def OnTurnProcessed(self, Result):
        """
        Render the assistant reply and the next event.
        """

        self.SetBusy(False, "Session running")

        if Result.get("type") == "turn":
            Reply = Result.get("assistantreply", "")
            if Reply:
                self.AddMessage("Assistant", Reply)
            self.HandleSessionEvent(Result.get("next", {}))
        else:
            self.HandleSessionEvent(Result)

    def HandleSessionEvent(self, Event):
        """
        Render question, status, or finished events.
        """

        EventType = Event.get("type")

        if EventType == "question":
            Prefix = Event.get("promptlabel") or ("Follow-up" if Event.get("isfollowup") else "Journal")
            QuestionText = Event.get("question", "")
            self.ProgressLabel.configure(text=f"Entry: {Event.get('questionindex', '-')}")
            self.AddMessage("Assistant", f"{Prefix}: {QuestionText}")
            self.SetBusy(False, "Waiting for your journal entry")
            return

        if EventType == "finished":
            self.ShowFinalResult(Event)
            return

        if EventType == "status":
            self.StatusLabel.configure(text=f"Status: {Event.get('message', '')}")

    def FinishSession(self):
        """
        Finish the current session and export results.
        """

        if self.IsBusy or not self.Session:
            return

        self.SetBusy(True, "Generating final summary")

        def Worker():
            try:
                Event = self.Session.FinishSession()
                self.after(0, lambda: self.ShowFinalResult(Event))
            except Exception as Error:
                Message = str(Error)
                self.after(0, lambda: self.OnBackgroundError(Message))

        threading.Thread(target=Worker, daemon=True).start()

    def ShowFinalResult(self, Event):
        """
        Display final scores and summary on page 1.
        """

        self.SetBusy(False, "Session complete")
        self.SetInputEnabled(False)
        self.FinishButton.configure(state="disabled")
        self.StartButton.configure(text="Start session")
        self.ReflectionControl.configure(state="normal")
        self.ModeControl.configure(state="normal")
        self.VoiceSwitch.configure(state="normal")
        self.LiveEvaluationSwitch.configure(state="normal")

        # Added logic to hide the camera feed after session finishes.
        self.StopPreviewLoop()
        self.SetPreviewPlaceholder("Webcam preview stopped.")

        SummaryText = FormatFinalResult(Event)
        self.SetResultText(SummaryText)

        self.AddMessage("Assistant", "Session complete. Your final reflection is ready on the right.")
        self.App.HistoryPage.Refresh()
        if Event.get("liveevaluationenabled") and not self.LiveFeedbackAsked:
            self.LiveFeedbackAsked = True
            self.OpenLiveEvaluationDialog()

    def OpenLiveEvaluationDialog(self):
        """
        Ask for a simple live-evaluation rating and notes.
        """

        Dialog = ctk.CTkToplevel(self)
        Dialog.title("Live Evaluation")
        Dialog.geometry("520x360")
        Dialog.transient(self.winfo_toplevel())
        Dialog.grab_set()
        Dialog.configure(fg_color=Theme["app_bg"])
        Dialog.grid_columnconfigure(0, weight=1)
        Dialog.grid_rowconfigure(3, weight=1)

        Title = ctk.CTkLabel(
            Dialog,
            text="Rate this LLM session",
            font=ctk.CTkFont(size=22, weight="bold"),
            text_color=Theme["ink"],
        )
        Title.grid(row=0, column=0, padx=18, pady=(18, 8), sticky="w")

        HelpText = ctk.CTkLabel(
            Dialog,
            text="This saves live LLM evaluation evidence. Use 1 = poor and 5 = excellent.",
            wraplength=470,
            justify="left",
            text_color=Theme["muted_ink"],
        )
        HelpText.grid(row=1, column=0, padx=18, pady=(0, 12), sticky="w")

        RatingVar = ctk.StringVar(value="4")
        RatingControl = ctk.CTkSegmentedButton(
            Dialog,
            values=["1", "2", "3", "4", "5"],
            variable=RatingVar,
            fg_color=Theme["panel_alt"],
            selected_color=Theme["accent"],
            selected_hover_color=Theme["button_hover"],
            unselected_color=Theme["panel_alt"],
            unselected_hover_color=Theme["border"],
            text_color=Theme["ink"],
        )
        RatingControl.grid(row=2, column=0, padx=18, pady=(0, 12), sticky="ew")

        NotesBox = ctk.CTkTextbox(
            Dialog,
            wrap="word",
            fg_color=Theme["input_bg"],
            text_color=Theme["ink"],
        )
        NotesBox.grid(row=3, column=0, padx=18, pady=(0, 12), sticky="nsew")
        NotesBox.insert("1.0", "Notes, issues, or observations...")

        ButtonRow = ctk.CTkFrame(Dialog, fg_color="transparent")
        ButtonRow.grid(row=4, column=0, padx=18, pady=(0, 18), sticky="e")

        def SaveFeedback():
            RatingText = RatingVar.get().strip()
            UserRating = int(RatingText) if RatingText else None
            UserNotes = NotesBox.get("1.0", "end").strip()
            if UserNotes == "Notes, issues, or observations...":
                UserNotes = ""
            SavedPath = ""
            if self.Session is not None:
                SavedPath = self.Session.SaveLiveEvaluationFeedback(
                    UserRating=UserRating,
                    UserNotes=UserNotes,
                )
            if SavedPath:
                self.AddMessage("Assistant", f"Live evaluation saved to: {SavedPath}")
            Dialog.destroy()

        SaveButton = ctk.CTkButton(
            ButtonRow,
            text="Save evaluation",
            command=SaveFeedback,
            **PrimaryButtonStyle,
        )
        SaveButton.grid(row=0, column=0, padx=(0, 8))

        SkipButton = ctk.CTkButton(
            ButtonRow,
            text="Skip",
            command=Dialog.destroy,
            **QuietButtonStyle,
        )
        SkipButton.grid(row=0, column=1)

    def SetResultText(self, Text):
        """
        Replace the result panel text.
        """

        self.ResultBox.configure(state="normal")
        self.ResultBox.delete("1.0", "end")
        self.ResultBox.insert("1.0", Text)
        self.ResultBox.configure(state="disabled")

    def UpdatePreview(self):
        """
        Refresh embedded webcam preview and live emotion labels.
        """

        if not self.Session or self.Session.Finished:
            self.PreviewLoopStarted = False
            self.PreviewAfterId = None
            return

        try:
            Frame = self.Session.GetPreviewFrame()
            if Frame is not None:
                self.SetPreviewFrame(Frame)
            else:
                Tracker = getattr(self.Session, "Tracker", None)
                if Tracker is not None and not Tracker.Running:
                    self.SetPreviewPlaceholder("Webcam unavailable.")
                    self.StatusLabel.configure(text="Status: Webcam unavailable")
                    self.PreviewLoopStarted = False
                    self.PreviewAfterId = None
                    return

            Emotion = self.Session.GetEmotionSnapshot()
            if Emotion:
                Stable = Emotion.get("stableemotion", "-")
                Confidence = Emotion.get("avgconfidence", 0)
                FaceDetected = "yes" if Emotion.get("facedetected") else "no"
                self.EmotionLabel.configure(text=f"Emotion: {Stable} ({Confidence:.2f})")
                self.FaceLabel.configure(text=f"Face detected: {FaceDetected}")
        except tkinter.TclError:
            self.PreviewLoopStarted = False
            self.PreviewAfterId = None
            return

        self.PreviewAfterId = self.after(150, self.UpdatePreview)

    def StopPreviewLoop(self):
        """
        Cancel any queued webcam-preview refresh.
        """

        if self.PreviewAfterId is not None:
            try:
                self.after_cancel(self.PreviewAfterId)
            except tkinter.TclError:
                pass

        self.PreviewAfterId = None
        self.PreviewLoopStarted = False

    def OnBackgroundError(self, Message):
        """
        Show background errors without crashing the GUI.
        """

        self.SetBusy(False, "Error")
        if not self.Session or self.Session.Finished:
            self.ReflectionControl.configure(state="normal")
            self.ModeControl.configure(state="normal")
            self.VoiceSwitch.configure(state="normal")
            self.LiveEvaluationSwitch.configure(state="normal")
        self.AddMessage("Assistant", f"Something went wrong: {Message}")

    def StopSession(self):
        """
        Stop the current session if the app is closing.
        """

        if self.Session and not self.Session.Finished:
            self.Session.Stop()
        self.StopPreviewLoop()
