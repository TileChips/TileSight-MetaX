; ModuleID = '/data/c500/c500_learning/run/c500_bandwidth15_peak_20261120_6a58f1d2/source/bandwidth15_peak.maca'
source_filename = "/data/c500/c500_learning/run/c500_bandwidth15_peak_20261120_6a58f1d2/source/bandwidth15_peak.maca"
target datalayout = "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7"
target triple = "mxc-metax-macahca"

%struct.mcDevMallocInfo.0 = type { i32, i32, ptr }

$_Z12prewarm_readILi128ELi4EEvPVKDv4_jPS0_j = comdat any

$_Z12ceiling_readILi128ELi4EEvPVKDv4_jPS0_jjPj = comdat any

$_Z12prewarm_readILi128ELi8EEvPVKDv4_jPS0_j = comdat any

$_Z12ceiling_readILi128ELi8EEvPVKDv4_jPS0_jjPj = comdat any

$_Z12prewarm_readILi128ELi16EEvPVKDv4_jPS0_j = comdat any

$_Z12ceiling_readILi128ELi16EEvPVKDv4_jPS0_jjPj = comdat any

$_Z12prewarm_readILi128ELi32EEvPVKDv4_jPS0_j = comdat any

$_Z12ceiling_readILi128ELi32EEvPVKDv4_jPS0_jjPj = comdat any

$_Z12prewarm_readILi256ELi4EEvPVKDv4_jPS0_j = comdat any

$_Z12ceiling_readILi256ELi4EEvPVKDv4_jPS0_jjPj = comdat any

$_Z12prewarm_readILi256ELi8EEvPVKDv4_jPS0_j = comdat any

$_Z12ceiling_readILi256ELi8EEvPVKDv4_jPS0_jjPj = comdat any

$_Z12prewarm_readILi256ELi16EEvPVKDv4_jPS0_j = comdat any

$_Z12ceiling_readILi256ELi16EEvPVKDv4_jPS0_jjPj = comdat any

$_Z12prewarm_readILi256ELi32EEvPVKDv4_jPS0_j = comdat any

$_Z12ceiling_readILi256ELi32EEvPVKDv4_jPS0_jjPj = comdat any

@mcDeviceMemoryInfo = weak protected addrspace(1) externally_initialized global [1 x %struct.mcDevMallocInfo.0] zeroinitializer, align 8
@llvm.compiler.used = appending addrspace(1) global [1 x ptr] [ptr addrspacecast (ptr addrspace(1) @mcDeviceMemoryInfo to ptr)], section "llvm.metadata"

; Function Attrs: mustprogress noreturn nounwind
define weak void @__cxa_pure_virtual() local_unnamed_addr #0 {
entry:
  tail call void @llvm.trap()
  unreachable
}

; Function Attrs: cold noreturn nounwind memory(inaccessiblemem: write)
declare void @llvm.trap() #1

; Function Attrs: mustprogress noreturn nounwind
define weak void @__cxa_deleted_virtual() local_unnamed_addr #0 {
entry:
  tail call void @llvm.trap()
  unreachable
}

; Function Attrs: mustprogress nounwind
define weak protected void @__mcImplicitDeviceSynchronize() local_unnamed_addr #2 {
entry:
  %0 = tail call ptr addrspace(4) @llvm.mxc.implicitarg.ptr()
  %arrayidx.i.i = getelementptr inbounds i8, ptr addrspace(4) %0, i64 32
  %1 = load i64, ptr addrspace(4) %arrayidx.i.i, align 8, !tbaa !2
  %2 = inttoptr i64 %1 to ptr
  %arrayidx.i32.i = getelementptr inbounds i8, ptr addrspace(4) %0, i64 40
  %3 = load i64, ptr addrspace(4) %arrayidx.i32.i, align 8, !tbaa !2
  %4 = inttoptr i64 %3 to ptr
  %current_counter.i = getelementptr inbounds i8, ptr %4, i64 12
  %thread_counter.i = getelementptr inbounds i8, ptr %4, i64 16
  %5 = load ptr, ptr %thread_counter.i, align 8, !tbaa !6
  %cmp.not.i = icmp eq ptr %5, null
  br i1 %cmp.not.i, label %if.end.i, label %if.then.i

if.then.i:                                        ; preds = %entry
  %6 = tail call align 4 dereferenceable(64) ptr addrspace(4) @llvm.mxc.dispatch.ptr()
  %7 = getelementptr inbounds i8, ptr addrspace(4) %6, i64 12
  %8 = load i32, ptr addrspace(4) %7, align 4, !range !13, !invariant.load !14
  %9 = getelementptr inbounds i8, ptr addrspace(4) %6, i64 4
  %10 = load i32, ptr addrspace(4) %9, align 4, !invariant.load !14
  %conv.i14.i.i = and i32 %10, 65535
  %div.i15.i.i = udiv i32 %8, %conv.i14.i.i
  %mul.i16.i.i = mul i32 %div.i15.i.i, %conv.i14.i.i
  %cmp.i17.i.i = icmp ugt i32 %8, %mul.i16.i.i
  %conv2.i18.i.i = zext i1 %cmp.i17.i.i to i32
  %add.i19.i.i = add nuw i32 %div.i15.i.i, %conv2.i18.i.i
  %11 = getelementptr inbounds i8, ptr addrspace(4) %6, i64 16
  %12 = load i32, ptr addrspace(4) %11, align 4, !range !13, !invariant.load !14
  %13 = lshr i32 %10, 16
  %div.i.i.i = udiv i32 %12, %13
  %mul.i.i.i = mul i32 %div.i.i.i, %13
  %cmp.i.i.i = icmp ugt i32 %12, %mul.i.i.i
  %conv2.i.i.i = zext i1 %cmp.i.i.i to i32
  %add.i.i.i = add nuw i32 %div.i.i.i, %conv2.i.i.i
  %14 = tail call noundef range(i32 0, 2147483647) i32 @llvm.mxc.block.id.z(), !range !15
  %mul.i.i = mul i32 %add.i.i.i, %14
  %15 = tail call noundef range(i32 0, 2147483647) i32 @llvm.mxc.block.id.y(), !range !15
  %mul320.i.i = add i32 %mul.i.i, %15
  %add.i.i = mul i32 %mul320.i.i, %add.i19.i.i
  %16 = tail call noundef range(i32 0, 2147483647) i32 @llvm.mxc.block.id.x(), !range !15
  %add8.i.i = add i32 %add.i.i, %16
  %conv.i.i = zext i32 %add8.i.i to i64
  %arrayidx.i = getelementptr inbounds i32, ptr %5, i64 %conv.i.i
  %17 = tail call i1 @llvm.mxc.is.private(ptr nonnull %arrayidx.i)
  br label %while.cond.i

while.cond.i:                                     ; preds = %while.body.i, %if.then.i
  br i1 %17, label %if.then.i.i, label %if.end.i.i

if.then.i.i:                                      ; preds = %while.cond.i
  %18 = load i32, ptr %arrayidx.i, align 4, !tbaa !16
  br label %_Z9atomicAddPii.exit.i

if.end.i.i:                                       ; preds = %while.cond.i
  %19 = atomicrmw or ptr %arrayidx.i, i32 0 syncscope("device-one-as") monotonic, align 4
  br label %_Z9atomicAddPii.exit.i

_Z9atomicAddPii.exit.i:                           ; preds = %if.end.i.i, %if.then.i.i
  %retval.0.i.i = phi i32 [ %18, %if.then.i.i ], [ %19, %if.end.i.i ]
  %cmp6.i = icmp sgt i32 %retval.0.i.i, 0
  br i1 %cmp6.i, label %while.body.i, label %if.end.i

while.body.i:                                     ; preds = %_Z9atomicAddPii.exit.i
  tail call void @llvm.mxc.sleep(i32 1)
  br label %while.cond.i, !llvm.loop !17

if.end.i:                                         ; preds = %_Z9atomicAddPii.exit.i, %entry
  %20 = tail call i1 @llvm.mxc.is.private(ptr nonnull %current_counter.i)
  br i1 %20, label %if.then.i36.i, label %if.end.i34.i

if.then.i36.i:                                    ; preds = %if.end.i
  %21 = load i32, ptr %current_counter.i, align 4, !tbaa !16
  %add.i37.i = add nsw i32 %21, -1
  store i32 %add.i37.i, ptr %current_counter.i, align 4, !tbaa !16
  br label %_Z9atomicAddPii.exit38.i

if.end.i34.i:                                     ; preds = %if.end.i
  %22 = atomicrmw add ptr %current_counter.i, i32 -1 syncscope("device-one-as") monotonic, align 4
  br label %_Z9atomicAddPii.exit38.i

_Z9atomicAddPii.exit38.i:                         ; preds = %if.end.i34.i, %if.then.i36.i
  %retval.0.i35.i = phi i32 [ %21, %if.then.i36.i ], [ %22, %if.end.i34.i ]
  %call_deep.i = getelementptr inbounds i8, ptr %4, i64 4
  %23 = load i32, ptr %call_deep.i, align 4, !tbaa !19
  %cmp8.i = icmp eq i32 %23, 0
  br i1 %cmp8.i, label %if.then9.i, label %if.else.i

if.then9.i:                                       ; preds = %_Z9atomicAddPii.exit38.i
  %cmp10.i = icmp slt i32 %retval.0.i35.i, 2
  br i1 %cmp10.i, label %if.then11.i, label %__mcImplicitDeviceSynchronizeImpl.exit

if.then11.i:                                      ; preds = %if.then9.i
  tail call void @llvm.mxc.sleep(i32 30)
  br label %__mcImplicitDeviceSynchronizeImpl.exit

if.else.i:                                        ; preds = %_Z9atomicAddPii.exit38.i
  %parent_wrap13.i = getelementptr inbounds i8, ptr %4, i64 24
  %24 = load ptr, ptr %parent_wrap13.i, align 8, !tbaa !20
  %25 = load i32, ptr %4, align 8, !tbaa !21
  %thread_counter15.i = getelementptr inbounds i8, ptr %24, i64 16
  %26 = load ptr, ptr %thread_counter15.i, align 8, !tbaa !6
  %idxprom.i = zext i32 %25 to i64
  %arrayidx16.i = getelementptr inbounds i32, ptr %26, i64 %idxprom.i
  %cmp17.i = icmp slt i32 %retval.0.i35.i, 2
  br i1 %cmp17.i, label %if.then18.i, label %if.end20.i

if.then18.i:                                      ; preds = %if.else.i
  %mqlwrap_slots.i = getelementptr inbounds i8, ptr %2, i64 24
  %27 = load ptr, ptr %mqlwrap_slots.i, align 8, !tbaa !22
  %sub.ptr.rhs.cast.i = ptrtoint ptr %27 to i64
  %sub.ptr.sub.i = sub i64 %3, %sub.ptr.rhs.cast.i
  %sub.ptr.div.i = sdiv exact i64 %sub.ptr.sub.i, 96
  %mqlwrap_slot_mask.i = getelementptr inbounds i8, ptr %2, i64 80
  %28 = load i64, ptr %mqlwrap_slot_mask.i, align 8, !tbaa !24
  %29 = inttoptr i64 %28 to ptr
  %idx.ext.i.i = and i64 %sub.ptr.div.i, 4294967295
  %add.ptr.i.i = getelementptr inbounds i32, ptr %29, i64 %idx.ext.i.i
  %30 = tail call i1 @llvm.mxc.is.private(ptr %add.ptr.i.i)
  br i1 %30, label %if.then.i.i.i, label %if.end.i.i.i

if.then.i.i.i:                                    ; preds = %if.then18.i
  %31 = load i32, ptr %add.ptr.i.i, align 4, !tbaa !16
  %and.i.i.i = and i32 %31, 2147483647
  store i32 %and.i.i.i, ptr %add.ptr.i.i, align 4, !tbaa !16
  br label %if.end20.i

if.end.i.i.i:                                     ; preds = %if.then18.i
  %32 = atomicrmw and ptr %add.ptr.i.i, i32 2147483647 syncscope("device-one-as") monotonic, align 4
  br label %if.end20.i

if.end20.i:                                       ; preds = %if.end.i.i.i, %if.then.i.i.i, %if.else.i
  %33 = tail call i1 @llvm.mxc.is.private(ptr %arrayidx16.i)
  br i1 %33, label %if.then.i41.i, label %if.end.i39.i

if.then.i41.i:                                    ; preds = %if.end20.i
  %34 = load i32, ptr %arrayidx16.i, align 4, !tbaa !16
  %add.i42.i = add nsw i32 %34, -1
  store i32 %add.i42.i, ptr %arrayidx16.i, align 4, !tbaa !16
  br label %__mcImplicitDeviceSynchronizeImpl.exit

if.end.i39.i:                                     ; preds = %if.end20.i
  %35 = atomicrmw add ptr %arrayidx16.i, i32 -1 syncscope("device-one-as") monotonic, align 4
  br label %__mcImplicitDeviceSynchronizeImpl.exit

__mcImplicitDeviceSynchronizeImpl.exit:           ; preds = %if.then9.i, %if.then11.i, %if.then.i41.i, %if.end.i39.i
  ret void
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind memory(argmem: write)
define protected metaxgpu_kernel void @_Z17initialize_regionPDv4_jj(ptr addrspace(1) nocapture noundef writeonly %data.coerce, i32 noundef %count) local_unnamed_addr #3 {
entry:
  %0 = tail call noundef range(i32 0, 2147483647) i32 @llvm.mxc.block.id.x(), !range !15
  %1 = tail call align 4 dereferenceable(64) ptr addrspace(4) @llvm.mxc.dispatch.ptr()
  %2 = getelementptr inbounds i8, ptr addrspace(4) %1, i64 4
  %3 = load i16, ptr addrspace(4) %2, align 4, !range !25, !invariant.load !14
  %conv = zext nneg i16 %3 to i32
  %mul = mul i32 %0, %conv
  %4 = tail call noundef range(i32 0, 1024) i32 @llvm.mxc.thread.id.x(), !range !26
  %add = add i32 %mul, %4
  %cmp15 = icmp ult i32 %add, %count
  br i1 %cmp15, label %for.body.lr.ph, label %for.cond.cleanup

for.body.lr.ph:                                   ; preds = %entry
  %5 = getelementptr inbounds i8, ptr addrspace(4) %1, i64 12
  %6 = load i32, ptr addrspace(4) %5, align 4, !range !13, !invariant.load !14
  %div.i = udiv i32 %6, %conv
  %mul.i = mul i32 %div.i, %conv
  %cmp.i = icmp ugt i32 %6, %mul.i
  %conv2.i = zext i1 %cmp.i to i32
  %add.i = add nuw i32 %div.i, %conv2.i
  %mul8 = mul i32 %add.i, %conv
  br label %for.body

for.cond.cleanup:                                 ; preds = %for.body, %entry
  ret void

for.body:                                         ; preds = %for.body.lr.ph, %for.body
  %i.016 = phi i32 [ %add, %for.body.lr.ph ], [ %add9, %for.body ]
  %mul.i13 = mul i32 %i.016, 1664525
  %add.i14 = add i32 %mul.i13, 1013904223
  %xor.i = xor i32 %i.016, -1640531527
  %mul1.i = mul i32 %xor.i, -2048144777
  %vecinit.i = insertelement <4 x i32> poison, i32 %add.i14, i64 0
  %vecinit2.i = insertelement <4 x i32> %vecinit.i, i32 %mul1.i, i64 1
  %shr.i = lshr i32 %mul1.i, 7
  %xor3.i = xor i32 %shr.i, %add.i14
  %vecinit4.i = insertelement <4 x i32> %vecinit2.i, i32 %xor3.i, i64 2
  %shl.i = shl i32 %add.i14, 3
  %add5.i = add i32 %shl.i, %mul1.i
  %vecinit6.i = insertelement <4 x i32> %vecinit4.i, i32 %add5.i, i64 3
  %idxprom = zext i32 %i.016 to i64
  %arrayidx = getelementptr inbounds <4 x i32>, ptr addrspace(1) %data.coerce, i64 %idxprom
  store <4 x i32> %vecinit6.i, ptr addrspace(1) %arrayidx, align 16, !tbaa !27
  %add9 = add i32 %mul8, %i.016
  %cmp = icmp ult i32 %add9, %count
  br i1 %cmp, label %for.body, label %for.cond.cleanup, !llvm.loop !28
}

; Function Attrs: mustprogress nofree norecurse nounwind memory(argmem: readwrite, inaccessiblemem: readwrite)
define protected metaxgpu_kernel void @_Z12evict_regionPVDv4_jj(ptr addrspace(1) noundef %data.coerce, i32 noundef %count) local_unnamed_addr #4 {
entry:
  %0 = tail call noundef range(i32 0, 2147483647) i32 @llvm.mxc.block.id.x(), !range !15
  %1 = tail call align 4 dereferenceable(64) ptr addrspace(4) @llvm.mxc.dispatch.ptr()
  %2 = getelementptr inbounds i8, ptr addrspace(4) %1, i64 4
  %3 = load i16, ptr addrspace(4) %2, align 4, !range !25, !invariant.load !14
  %conv = zext nneg i16 %3 to i32
  %mul = mul i32 %0, %conv
  %4 = tail call noundef range(i32 0, 1024) i32 @llvm.mxc.thread.id.x(), !range !26
  %add = add i32 %mul, %4
  %cmp15 = icmp ult i32 %add, %count
  br i1 %cmp15, label %for.body.lr.ph, label %for.cond.cleanup

for.body.lr.ph:                                   ; preds = %entry
  %5 = getelementptr inbounds i8, ptr addrspace(4) %1, i64 12
  %6 = load i32, ptr addrspace(4) %5, align 4, !range !13
  br label %for.body

for.cond.cleanup:                                 ; preds = %for.body, %entry
  ret void

for.body:                                         ; preds = %for.body.lr.ph, %for.body
  %i.016 = phi i32 [ %add, %for.body.lr.ph ], [ %add10, %for.body ]
  %idxprom = zext i32 %i.016 to i64
  %arrayidx = getelementptr inbounds <4 x i32>, ptr addrspace(1) %data.coerce, i64 %idxprom
  %7 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx, align 16, !tbaa !27
  %xor = xor <4 x i32> %7, <i32 1, i32 3, i32 7, i32 15>
  store volatile <4 x i32> %xor, ptr addrspace(1) %arrayidx, align 16, !tbaa !27
  %div.i = udiv i32 %6, %conv
  %mul.i = mul i32 %div.i, %conv
  %cmp.i = icmp ugt i32 %6, %mul.i
  %conv2.i = zext i1 %cmp.i to i32
  %add.i = add nuw i32 %div.i, %conv2.i
  %mul9 = mul i32 %add.i, %conv
  %add10 = add i32 %mul9, %i.016
  %cmp = icmp ult i32 %add10, %count
  br i1 %cmp, label %for.body, label %for.cond.cleanup, !llvm.loop !29
}

; Function Attrs: mustprogress nofree nosync nounwind speculatable willreturn memory(none)
declare i32 @llvm.mxc.block.id.x() #5

; Function Attrs: mustprogress nofree nosync nounwind speculatable willreturn memory(none)
declare align 4 ptr addrspace(4) @llvm.mxc.dispatch.ptr() #5

; Function Attrs: mustprogress nofree nosync nounwind speculatable willreturn memory(none)
declare i32 @llvm.mxc.thread.id.x() #5

; Function Attrs: mustprogress nofree norecurse nounwind memory(argmem: readwrite, inaccessiblemem: readwrite)
define protected metaxgpu_kernel void @_Z12prewarm_readILi128ELi4EEvPVKDv4_jPS0_j(ptr addrspace(1) noundef %input.coerce, ptr addrspace(1) nocapture noundef writeonly %output.coerce, i32 noundef %per_cta) local_unnamed_addr #6 comdat {
entry:
  %0 = tail call noundef range(i32 0, 2147483647) i32 @llvm.mxc.block.id.x(), !range !15
  %mul.i = mul i32 %0, %per_cta
  %cmp7.i5.not = icmp eq i32 %per_cta, 0
  %.pre = tail call noundef range(i32 0, 1024) i32 @llvm.mxc.thread.id.x(), !range !26
  br i1 %cmp7.i5.not, label %for.cond34.i.preheader, label %for.cond11.i.preheader

for.cond11.i.preheader:                           ; preds = %entry, %if.end.i.3
  %last.i.sroa.11.0 = phi <4 x i32> [ %last.i.sroa.11.2, %if.end.i.3 ], [ zeroinitializer, %entry ]
  %last.i.sroa.8.0 = phi <4 x i32> [ %last.i.sroa.8.2, %if.end.i.3 ], [ zeroinitializer, %entry ]
  %last.i.sroa.5.0 = phi <4 x i32> [ %last.i.sroa.5.2, %if.end.i.3 ], [ zeroinitializer, %entry ]
  %last.i.sroa.0.0 = phi <4 x i32> [ %last.i.sroa.0.2, %if.end.i.3 ], [ zeroinitializer, %entry ]
  %base.0.i6 = phi i32 [ %add28.i, %if.end.i.3 ], [ 0, %entry ]
  %add.i = add i32 %base.0.i6, %.pre
  %cmp18.i = icmp ult i32 %add.i, %per_cta
  br i1 %cmp18.i, label %if.then.i, label %if.end.i

for.cond34.i.preheader.loopexit:                  ; preds = %if.end.i.3
  %1 = xor <4 x i32> %last.i.sroa.5.2, %last.i.sroa.0.2
  %2 = xor <4 x i32> %last.i.sroa.8.2, %1
  %3 = xor <4 x i32> %last.i.sroa.11.2, %2
  br label %for.cond34.i.preheader

for.cond34.i.preheader:                           ; preds = %entry, %for.cond34.i.preheader.loopexit
  %xor.i.3 = phi <4 x i32> [ %3, %for.cond34.i.preheader.loopexit ], [ zeroinitializer, %entry ]
  %mul44.i = shl i32 %0, 7
  %add46.i = add i32 %mul44.i, %.pre
  %idxprom47.i = zext i32 %add46.i to i64
  %arrayidx48.i = getelementptr inbounds <4 x i32>, ptr addrspace(1) %output.coerce, i64 %idxprom47.i
  store <4 x i32> %xor.i.3, ptr addrspace(1) %arrayidx48.i, align 16, !tbaa !27
  ret void

if.then.i:                                        ; preds = %for.cond11.i.preheader
  %add19.i = add i32 %add.i, %mul.i
  %idxprom20.i = zext i32 %add19.i to i64
  %arrayidx21.i = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i
  %4 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i, align 16, !tbaa !27
  br label %if.end.i

if.end.i:                                         ; preds = %if.then.i, %for.cond11.i.preheader
  %last.i.sroa.0.2 = phi <4 x i32> [ %4, %if.then.i ], [ %last.i.sroa.0.0, %for.cond11.i.preheader ]
  %add17.i.1 = add i32 %add.i, 128
  %cmp18.i.1 = icmp ult i32 %add17.i.1, %per_cta
  br i1 %cmp18.i.1, label %if.then.i.1, label %if.end.i.1

if.then.i.1:                                      ; preds = %if.end.i
  %add19.i.1 = add i32 %add17.i.1, %mul.i
  %idxprom20.i.1 = zext i32 %add19.i.1 to i64
  %arrayidx21.i.1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.1
  %5 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.1, align 16, !tbaa !27
  br label %if.end.i.1

if.end.i.1:                                       ; preds = %if.then.i.1, %if.end.i
  %last.i.sroa.5.2 = phi <4 x i32> [ %5, %if.then.i.1 ], [ %last.i.sroa.5.0, %if.end.i ]
  %add17.i.2 = add i32 %add.i, 256
  %cmp18.i.2 = icmp ult i32 %add17.i.2, %per_cta
  br i1 %cmp18.i.2, label %if.then.i.2, label %if.end.i.2

if.then.i.2:                                      ; preds = %if.end.i.1
  %add19.i.2 = add i32 %add17.i.2, %mul.i
  %idxprom20.i.2 = zext i32 %add19.i.2 to i64
  %arrayidx21.i.2 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.2
  %6 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.2, align 16, !tbaa !27
  br label %if.end.i.2

if.end.i.2:                                       ; preds = %if.then.i.2, %if.end.i.1
  %last.i.sroa.8.2 = phi <4 x i32> [ %6, %if.then.i.2 ], [ %last.i.sroa.8.0, %if.end.i.1 ]
  %add17.i.3 = add i32 %add.i, 384
  %cmp18.i.3 = icmp ult i32 %add17.i.3, %per_cta
  br i1 %cmp18.i.3, label %if.then.i.3, label %if.end.i.3

if.then.i.3:                                      ; preds = %if.end.i.2
  %add19.i.3 = add i32 %add17.i.3, %mul.i
  %idxprom20.i.3 = zext i32 %add19.i.3 to i64
  %arrayidx21.i.3 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.3
  %7 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.3, align 16, !tbaa !27
  br label %if.end.i.3

if.end.i.3:                                       ; preds = %if.then.i.3, %if.end.i.2
  %last.i.sroa.11.2 = phi <4 x i32> [ %7, %if.then.i.3 ], [ %last.i.sroa.11.0, %if.end.i.2 ]
  %add28.i = add i32 %base.0.i6, 512
  %cmp7.i = icmp ult i32 %add28.i, %per_cta
  br i1 %cmp7.i, label %for.cond11.i.preheader, label %for.cond34.i.preheader.loopexit, !llvm.loop !30
}

; Function Attrs: convergent mustprogress norecurse nounwind
define protected metaxgpu_kernel void @_Z12ceiling_readILi128ELi4EEvPVKDv4_jPS0_jjPj(ptr addrspace(1) noundef %input.coerce, ptr addrspace(1) nocapture noundef writeonly %output.coerce, i32 noundef %per_cta, i32 noundef %repeats, ptr addrspace(1) noundef %overlap.coerce) local_unnamed_addr #7 comdat {
entry:
  %cmp.not = icmp eq ptr addrspace(1) %overlap.coerce, null
  br i1 %cmp.not, label %if.end10, label %if.then

if.then:                                          ; preds = %entry
  %0 = tail call noundef range(i32 0, 1024) i32 @llvm.mxc.thread.id.x(), !range !26
  %cmp4 = icmp eq i32 %0, 0
  br i1 %cmp4, label %if.end.i27, label %if.end

if.end.i27:                                       ; preds = %if.then
  %1 = atomicrmw add ptr addrspace(1) %overlap.coerce, i32 1 syncscope("device-one-as") monotonic, align 4, !argrelate !31
  %add = add i32 %1, 1
  %add.ptr = getelementptr inbounds i8, ptr addrspace(1) %overlap.coerce, i64 4
  %2 = atomicrmw umax ptr addrspace(1) %add.ptr, i32 %add syncscope("device-one-as") monotonic, align 4, !argrelate !31
  %add.ptr8 = getelementptr inbounds i8, ptr addrspace(1) %overlap.coerce, i64 8
  %3 = atomicrmw add ptr addrspace(1) %add.ptr8, i32 1 syncscope("device-one-as") monotonic, align 4, !argrelate !31
  br label %if.end

if.end:                                           ; preds = %if.end.i27, %if.then
  fence syncscope("block") release
  tail call void @llvm.mxc.barrier()
  fence syncscope("block") acquire
  br label %if.end10

if.end10:                                         ; preds = %if.end, %entry
  %4 = tail call noundef range(i32 0, 2147483647) i32 @llvm.mxc.block.id.x(), !range !15
  %mul.i = mul i32 %4, %per_cta
  %cmp2.i50.not = icmp eq i32 %repeats, 0
  br i1 %cmp2.i50.not, label %if.end10.for.cond34.i.preheader_crit_edge, label %for.cond6.i.preheader.lr.ph

if.end10.for.cond34.i.preheader_crit_edge:        ; preds = %if.end10
  %.pre = tail call noundef range(i32 0, 1024) i32 @llvm.mxc.thread.id.x(), !range !26
  br label %for.cond34.i.preheader

for.cond6.i.preheader.lr.ph:                      ; preds = %if.end10
  %cmp7.i48.not = icmp eq i32 %per_cta, 0
  %5 = tail call range(i32 0, 1024) i32 @llvm.mxc.thread.id.x(), !range !26
  br i1 %cmp7.i48.not, label %for.cond34.i.preheader, label %for.cond6.i.preheader.us.preheader

for.cond6.i.preheader.us.preheader:               ; preds = %for.cond6.i.preheader.lr.ph
  %xtraiter = and i32 %repeats, 3
  %6 = icmp ult i32 %repeats, 4
  br i1 %6, label %for.cond34.i.preheader.loopexit.unr-lcssa, label %for.cond6.i.preheader.us.preheader.new

for.cond6.i.preheader.us.preheader.new:           ; preds = %for.cond6.i.preheader.us.preheader
  %unroll_iter = and i32 %repeats, -4
  br label %for.cond6.i.preheader.us

for.cond6.i.preheader.us:                         ; preds = %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.3, %for.cond6.i.preheader.us.preheader.new
  %last.i.sroa.11.0 = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader.new ], [ %last.i.sroa.11.1.3, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.3 ]
  %last.i.sroa.8.0 = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader.new ], [ %last.i.sroa.8.1.3, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.3 ]
  %last.i.sroa.5.0 = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader.new ], [ %last.i.sroa.5.1.3, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.3 ]
  %last.i.sroa.0.0 = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader.new ], [ %last.i.sroa.0.1.3, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.3 ]
  %niter = phi i32 [ 0, %for.cond6.i.preheader.us.preheader.new ], [ %niter.next.3, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.3 ]
  br label %for.cond11.i.preheader.us

if.then.i.us:                                     ; preds = %for.cond11.i.preheader.us
  %add19.i.us = add i32 %add.i.us, %mul.i
  %idxprom20.i.us = zext i32 %add19.i.us to i64
  %arrayidx21.i.us = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us
  %7 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us, align 16, !tbaa !27
  br label %if.end.i.us

if.end.i.us:                                      ; preds = %if.then.i.us, %for.cond11.i.preheader.us
  %last.i.sroa.0.1 = phi <4 x i32> [ %7, %if.then.i.us ], [ %last.i.sroa.0.2, %for.cond11.i.preheader.us ]
  %add17.i.us.1 = add i32 %add.i.us, 128
  %cmp18.i.us.1 = icmp ult i32 %add17.i.us.1, %per_cta
  br i1 %cmp18.i.us.1, label %if.then.i.us.1, label %if.end.i.us.1

if.then.i.us.1:                                   ; preds = %if.end.i.us
  %add19.i.us.1 = add i32 %add17.i.us.1, %mul.i
  %idxprom20.i.us.1 = zext i32 %add19.i.us.1 to i64
  %arrayidx21.i.us.1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.1
  %8 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.1, align 16, !tbaa !27
  br label %if.end.i.us.1

if.end.i.us.1:                                    ; preds = %if.then.i.us.1, %if.end.i.us
  %last.i.sroa.5.1 = phi <4 x i32> [ %8, %if.then.i.us.1 ], [ %last.i.sroa.5.2, %if.end.i.us ]
  %add17.i.us.2 = add i32 %add.i.us, 256
  %cmp18.i.us.2 = icmp ult i32 %add17.i.us.2, %per_cta
  br i1 %cmp18.i.us.2, label %if.then.i.us.2, label %if.end.i.us.2

if.then.i.us.2:                                   ; preds = %if.end.i.us.1
  %add19.i.us.2 = add i32 %add17.i.us.2, %mul.i
  %idxprom20.i.us.2 = zext i32 %add19.i.us.2 to i64
  %arrayidx21.i.us.2 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.2
  %9 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.2, align 16, !tbaa !27
  br label %if.end.i.us.2

if.end.i.us.2:                                    ; preds = %if.then.i.us.2, %if.end.i.us.1
  %last.i.sroa.8.1 = phi <4 x i32> [ %9, %if.then.i.us.2 ], [ %last.i.sroa.8.2, %if.end.i.us.1 ]
  %add17.i.us.3 = add i32 %add.i.us, 384
  %cmp18.i.us.3 = icmp ult i32 %add17.i.us.3, %per_cta
  br i1 %cmp18.i.us.3, label %if.then.i.us.3, label %if.end.i.us.3

if.then.i.us.3:                                   ; preds = %if.end.i.us.2
  %add19.i.us.3 = add i32 %add17.i.us.3, %mul.i
  %idxprom20.i.us.3 = zext i32 %add19.i.us.3 to i64
  %arrayidx21.i.us.3 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.3
  %10 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.3, align 16, !tbaa !27
  br label %if.end.i.us.3

if.end.i.us.3:                                    ; preds = %if.then.i.us.3, %if.end.i.us.2
  %last.i.sroa.11.1 = phi <4 x i32> [ %10, %if.then.i.us.3 ], [ %last.i.sroa.11.2, %if.end.i.us.2 ]
  %add28.i.us = add i32 %base.0.i49.us, 512
  %cmp7.i.us = icmp ult i32 %add28.i.us, %per_cta
  br i1 %cmp7.i.us, label %for.cond11.i.preheader.us, label %for.cond11.i.preheader.us.1, !llvm.loop !30

for.cond11.i.preheader.us:                        ; preds = %for.cond6.i.preheader.us, %if.end.i.us.3
  %last.i.sroa.11.2 = phi <4 x i32> [ %last.i.sroa.11.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.11.1, %if.end.i.us.3 ]
  %last.i.sroa.8.2 = phi <4 x i32> [ %last.i.sroa.8.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.8.1, %if.end.i.us.3 ]
  %last.i.sroa.5.2 = phi <4 x i32> [ %last.i.sroa.5.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.5.1, %if.end.i.us.3 ]
  %last.i.sroa.0.2 = phi <4 x i32> [ %last.i.sroa.0.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.0.1, %if.end.i.us.3 ]
  %base.0.i49.us = phi i32 [ 0, %for.cond6.i.preheader.us ], [ %add28.i.us, %if.end.i.us.3 ]
  %add.i.us = add i32 %base.0.i49.us, %5
  %cmp18.i.us = icmp ult i32 %add.i.us, %per_cta
  br i1 %cmp18.i.us, label %if.then.i.us, label %if.end.i.us

for.cond11.i.preheader.us.1:                      ; preds = %if.end.i.us.3, %if.end.i.us.3.1
  %last.i.sroa.11.2.1 = phi <4 x i32> [ %last.i.sroa.11.1.1, %if.end.i.us.3.1 ], [ %last.i.sroa.11.1, %if.end.i.us.3 ]
  %last.i.sroa.8.2.1 = phi <4 x i32> [ %last.i.sroa.8.1.1, %if.end.i.us.3.1 ], [ %last.i.sroa.8.1, %if.end.i.us.3 ]
  %last.i.sroa.5.2.1 = phi <4 x i32> [ %last.i.sroa.5.1.1, %if.end.i.us.3.1 ], [ %last.i.sroa.5.1, %if.end.i.us.3 ]
  %last.i.sroa.0.2.1 = phi <4 x i32> [ %last.i.sroa.0.1.1, %if.end.i.us.3.1 ], [ %last.i.sroa.0.1, %if.end.i.us.3 ]
  %base.0.i49.us.1 = phi i32 [ %add28.i.us.1, %if.end.i.us.3.1 ], [ 0, %if.end.i.us.3 ]
  %add.i.us.1 = add i32 %base.0.i49.us.1, %5
  %cmp18.i.us.162 = icmp ult i32 %add.i.us.1, %per_cta
  br i1 %cmp18.i.us.162, label %if.then.i.us.166, label %if.end.i.us.167

if.then.i.us.166:                                 ; preds = %for.cond11.i.preheader.us.1
  %add19.i.us.163 = add i32 %add.i.us.1, %mul.i
  %idxprom20.i.us.164 = zext i32 %add19.i.us.163 to i64
  %arrayidx21.i.us.165 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.164
  %11 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.165, align 16, !tbaa !27
  br label %if.end.i.us.167

if.end.i.us.167:                                  ; preds = %if.then.i.us.166, %for.cond11.i.preheader.us.1
  %last.i.sroa.0.1.1 = phi <4 x i32> [ %11, %if.then.i.us.166 ], [ %last.i.sroa.0.2.1, %for.cond11.i.preheader.us.1 ]
  %add17.i.us.1.1 = add i32 %add.i.us.1, 128
  %cmp18.i.us.1.1 = icmp ult i32 %add17.i.us.1.1, %per_cta
  br i1 %cmp18.i.us.1.1, label %if.then.i.us.1.1, label %if.end.i.us.1.1

if.then.i.us.1.1:                                 ; preds = %if.end.i.us.167
  %add19.i.us.1.1 = add i32 %add17.i.us.1.1, %mul.i
  %idxprom20.i.us.1.1 = zext i32 %add19.i.us.1.1 to i64
  %arrayidx21.i.us.1.1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.1.1
  %12 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.1.1, align 16, !tbaa !27
  br label %if.end.i.us.1.1

if.end.i.us.1.1:                                  ; preds = %if.then.i.us.1.1, %if.end.i.us.167
  %last.i.sroa.5.1.1 = phi <4 x i32> [ %12, %if.then.i.us.1.1 ], [ %last.i.sroa.5.2.1, %if.end.i.us.167 ]
  %add17.i.us.2.1 = add i32 %add.i.us.1, 256
  %cmp18.i.us.2.1 = icmp ult i32 %add17.i.us.2.1, %per_cta
  br i1 %cmp18.i.us.2.1, label %if.then.i.us.2.1, label %if.end.i.us.2.1

if.then.i.us.2.1:                                 ; preds = %if.end.i.us.1.1
  %add19.i.us.2.1 = add i32 %add17.i.us.2.1, %mul.i
  %idxprom20.i.us.2.1 = zext i32 %add19.i.us.2.1 to i64
  %arrayidx21.i.us.2.1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.2.1
  %13 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.2.1, align 16, !tbaa !27
  br label %if.end.i.us.2.1

if.end.i.us.2.1:                                  ; preds = %if.then.i.us.2.1, %if.end.i.us.1.1
  %last.i.sroa.8.1.1 = phi <4 x i32> [ %13, %if.then.i.us.2.1 ], [ %last.i.sroa.8.2.1, %if.end.i.us.1.1 ]
  %add17.i.us.3.1 = add i32 %add.i.us.1, 384
  %cmp18.i.us.3.1 = icmp ult i32 %add17.i.us.3.1, %per_cta
  br i1 %cmp18.i.us.3.1, label %if.then.i.us.3.1, label %if.end.i.us.3.1

if.then.i.us.3.1:                                 ; preds = %if.end.i.us.2.1
  %add19.i.us.3.1 = add i32 %add17.i.us.3.1, %mul.i
  %idxprom20.i.us.3.1 = zext i32 %add19.i.us.3.1 to i64
  %arrayidx21.i.us.3.1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.3.1
  %14 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.3.1, align 16, !tbaa !27
  br label %if.end.i.us.3.1

if.end.i.us.3.1:                                  ; preds = %if.then.i.us.3.1, %if.end.i.us.2.1
  %last.i.sroa.11.1.1 = phi <4 x i32> [ %14, %if.then.i.us.3.1 ], [ %last.i.sroa.11.2.1, %if.end.i.us.2.1 ]
  %add28.i.us.1 = add i32 %base.0.i49.us.1, 512
  %cmp7.i.us.1 = icmp ult i32 %add28.i.us.1, %per_cta
  br i1 %cmp7.i.us.1, label %for.cond11.i.preheader.us.1, label %for.cond11.i.preheader.us.2, !llvm.loop !30

for.cond11.i.preheader.us.2:                      ; preds = %if.end.i.us.3.1, %if.end.i.us.3.2
  %last.i.sroa.11.2.2 = phi <4 x i32> [ %last.i.sroa.11.1.2, %if.end.i.us.3.2 ], [ %last.i.sroa.11.1.1, %if.end.i.us.3.1 ]
  %last.i.sroa.8.2.2 = phi <4 x i32> [ %last.i.sroa.8.1.2, %if.end.i.us.3.2 ], [ %last.i.sroa.8.1.1, %if.end.i.us.3.1 ]
  %last.i.sroa.5.2.2 = phi <4 x i32> [ %last.i.sroa.5.1.2, %if.end.i.us.3.2 ], [ %last.i.sroa.5.1.1, %if.end.i.us.3.1 ]
  %last.i.sroa.0.2.2 = phi <4 x i32> [ %last.i.sroa.0.1.2, %if.end.i.us.3.2 ], [ %last.i.sroa.0.1.1, %if.end.i.us.3.1 ]
  %base.0.i49.us.2 = phi i32 [ %add28.i.us.2, %if.end.i.us.3.2 ], [ 0, %if.end.i.us.3.1 ]
  %add.i.us.2 = add i32 %base.0.i49.us.2, %5
  %cmp18.i.us.268 = icmp ult i32 %add.i.us.2, %per_cta
  br i1 %cmp18.i.us.268, label %if.then.i.us.272, label %if.end.i.us.273

if.then.i.us.272:                                 ; preds = %for.cond11.i.preheader.us.2
  %add19.i.us.269 = add i32 %add.i.us.2, %mul.i
  %idxprom20.i.us.270 = zext i32 %add19.i.us.269 to i64
  %arrayidx21.i.us.271 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.270
  %15 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.271, align 16, !tbaa !27
  br label %if.end.i.us.273

if.end.i.us.273:                                  ; preds = %if.then.i.us.272, %for.cond11.i.preheader.us.2
  %last.i.sroa.0.1.2 = phi <4 x i32> [ %15, %if.then.i.us.272 ], [ %last.i.sroa.0.2.2, %for.cond11.i.preheader.us.2 ]
  %add17.i.us.1.2 = add i32 %add.i.us.2, 128
  %cmp18.i.us.1.2 = icmp ult i32 %add17.i.us.1.2, %per_cta
  br i1 %cmp18.i.us.1.2, label %if.then.i.us.1.2, label %if.end.i.us.1.2

if.then.i.us.1.2:                                 ; preds = %if.end.i.us.273
  %add19.i.us.1.2 = add i32 %add17.i.us.1.2, %mul.i
  %idxprom20.i.us.1.2 = zext i32 %add19.i.us.1.2 to i64
  %arrayidx21.i.us.1.2 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.1.2
  %16 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.1.2, align 16, !tbaa !27
  br label %if.end.i.us.1.2

if.end.i.us.1.2:                                  ; preds = %if.then.i.us.1.2, %if.end.i.us.273
  %last.i.sroa.5.1.2 = phi <4 x i32> [ %16, %if.then.i.us.1.2 ], [ %last.i.sroa.5.2.2, %if.end.i.us.273 ]
  %add17.i.us.2.2 = add i32 %add.i.us.2, 256
  %cmp18.i.us.2.2 = icmp ult i32 %add17.i.us.2.2, %per_cta
  br i1 %cmp18.i.us.2.2, label %if.then.i.us.2.2, label %if.end.i.us.2.2

if.then.i.us.2.2:                                 ; preds = %if.end.i.us.1.2
  %add19.i.us.2.2 = add i32 %add17.i.us.2.2, %mul.i
  %idxprom20.i.us.2.2 = zext i32 %add19.i.us.2.2 to i64
  %arrayidx21.i.us.2.2 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.2.2
  %17 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.2.2, align 16, !tbaa !27
  br label %if.end.i.us.2.2

if.end.i.us.2.2:                                  ; preds = %if.then.i.us.2.2, %if.end.i.us.1.2
  %last.i.sroa.8.1.2 = phi <4 x i32> [ %17, %if.then.i.us.2.2 ], [ %last.i.sroa.8.2.2, %if.end.i.us.1.2 ]
  %add17.i.us.3.2 = add i32 %add.i.us.2, 384
  %cmp18.i.us.3.2 = icmp ult i32 %add17.i.us.3.2, %per_cta
  br i1 %cmp18.i.us.3.2, label %if.then.i.us.3.2, label %if.end.i.us.3.2

if.then.i.us.3.2:                                 ; preds = %if.end.i.us.2.2
  %add19.i.us.3.2 = add i32 %add17.i.us.3.2, %mul.i
  %idxprom20.i.us.3.2 = zext i32 %add19.i.us.3.2 to i64
  %arrayidx21.i.us.3.2 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.3.2
  %18 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.3.2, align 16, !tbaa !27
  br label %if.end.i.us.3.2

if.end.i.us.3.2:                                  ; preds = %if.then.i.us.3.2, %if.end.i.us.2.2
  %last.i.sroa.11.1.2 = phi <4 x i32> [ %18, %if.then.i.us.3.2 ], [ %last.i.sroa.11.2.2, %if.end.i.us.2.2 ]
  %add28.i.us.2 = add i32 %base.0.i49.us.2, 512
  %cmp7.i.us.2 = icmp ult i32 %add28.i.us.2, %per_cta
  br i1 %cmp7.i.us.2, label %for.cond11.i.preheader.us.2, label %for.cond11.i.preheader.us.3, !llvm.loop !30

for.cond11.i.preheader.us.3:                      ; preds = %if.end.i.us.3.2, %if.end.i.us.3.3
  %last.i.sroa.11.2.3 = phi <4 x i32> [ %last.i.sroa.11.1.3, %if.end.i.us.3.3 ], [ %last.i.sroa.11.1.2, %if.end.i.us.3.2 ]
  %last.i.sroa.8.2.3 = phi <4 x i32> [ %last.i.sroa.8.1.3, %if.end.i.us.3.3 ], [ %last.i.sroa.8.1.2, %if.end.i.us.3.2 ]
  %last.i.sroa.5.2.3 = phi <4 x i32> [ %last.i.sroa.5.1.3, %if.end.i.us.3.3 ], [ %last.i.sroa.5.1.2, %if.end.i.us.3.2 ]
  %last.i.sroa.0.2.3 = phi <4 x i32> [ %last.i.sroa.0.1.3, %if.end.i.us.3.3 ], [ %last.i.sroa.0.1.2, %if.end.i.us.3.2 ]
  %base.0.i49.us.3 = phi i32 [ %add28.i.us.3, %if.end.i.us.3.3 ], [ 0, %if.end.i.us.3.2 ]
  %add.i.us.3 = add i32 %base.0.i49.us.3, %5
  %cmp18.i.us.374 = icmp ult i32 %add.i.us.3, %per_cta
  br i1 %cmp18.i.us.374, label %if.then.i.us.378, label %if.end.i.us.379

if.then.i.us.378:                                 ; preds = %for.cond11.i.preheader.us.3
  %add19.i.us.375 = add i32 %add.i.us.3, %mul.i
  %idxprom20.i.us.376 = zext i32 %add19.i.us.375 to i64
  %arrayidx21.i.us.377 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.376
  %19 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.377, align 16, !tbaa !27
  br label %if.end.i.us.379

if.end.i.us.379:                                  ; preds = %if.then.i.us.378, %for.cond11.i.preheader.us.3
  %last.i.sroa.0.1.3 = phi <4 x i32> [ %19, %if.then.i.us.378 ], [ %last.i.sroa.0.2.3, %for.cond11.i.preheader.us.3 ]
  %add17.i.us.1.3 = add i32 %add.i.us.3, 128
  %cmp18.i.us.1.3 = icmp ult i32 %add17.i.us.1.3, %per_cta
  br i1 %cmp18.i.us.1.3, label %if.then.i.us.1.3, label %if.end.i.us.1.3

if.then.i.us.1.3:                                 ; preds = %if.end.i.us.379
  %add19.i.us.1.3 = add i32 %add17.i.us.1.3, %mul.i
  %idxprom20.i.us.1.3 = zext i32 %add19.i.us.1.3 to i64
  %arrayidx21.i.us.1.3 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.1.3
  %20 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.1.3, align 16, !tbaa !27
  br label %if.end.i.us.1.3

if.end.i.us.1.3:                                  ; preds = %if.then.i.us.1.3, %if.end.i.us.379
  %last.i.sroa.5.1.3 = phi <4 x i32> [ %20, %if.then.i.us.1.3 ], [ %last.i.sroa.5.2.3, %if.end.i.us.379 ]
  %add17.i.us.2.3 = add i32 %add.i.us.3, 256
  %cmp18.i.us.2.3 = icmp ult i32 %add17.i.us.2.3, %per_cta
  br i1 %cmp18.i.us.2.3, label %if.then.i.us.2.3, label %if.end.i.us.2.3

if.then.i.us.2.3:                                 ; preds = %if.end.i.us.1.3
  %add19.i.us.2.3 = add i32 %add17.i.us.2.3, %mul.i
  %idxprom20.i.us.2.3 = zext i32 %add19.i.us.2.3 to i64
  %arrayidx21.i.us.2.3 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.2.3
  %21 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.2.3, align 16, !tbaa !27
  br label %if.end.i.us.2.3

if.end.i.us.2.3:                                  ; preds = %if.then.i.us.2.3, %if.end.i.us.1.3
  %last.i.sroa.8.1.3 = phi <4 x i32> [ %21, %if.then.i.us.2.3 ], [ %last.i.sroa.8.2.3, %if.end.i.us.1.3 ]
  %add17.i.us.3.3 = add i32 %add.i.us.3, 384
  %cmp18.i.us.3.3 = icmp ult i32 %add17.i.us.3.3, %per_cta
  br i1 %cmp18.i.us.3.3, label %if.then.i.us.3.3, label %if.end.i.us.3.3

if.then.i.us.3.3:                                 ; preds = %if.end.i.us.2.3
  %add19.i.us.3.3 = add i32 %add17.i.us.3.3, %mul.i
  %idxprom20.i.us.3.3 = zext i32 %add19.i.us.3.3 to i64
  %arrayidx21.i.us.3.3 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.3.3
  %22 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.3.3, align 16, !tbaa !27
  br label %if.end.i.us.3.3

if.end.i.us.3.3:                                  ; preds = %if.then.i.us.3.3, %if.end.i.us.2.3
  %last.i.sroa.11.1.3 = phi <4 x i32> [ %22, %if.then.i.us.3.3 ], [ %last.i.sroa.11.2.3, %if.end.i.us.2.3 ]
  %add28.i.us.3 = add i32 %base.0.i49.us.3, 512
  %cmp7.i.us.3 = icmp ult i32 %add28.i.us.3, %per_cta
  br i1 %cmp7.i.us.3, label %for.cond11.i.preheader.us.3, label %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.3, !llvm.loop !30

for.cond6.i.for.cond.cleanup8.i_crit_edge.us.3:   ; preds = %if.end.i.us.3.3
  %niter.next.3 = add i32 %niter, 4
  %niter.ncmp.3 = icmp eq i32 %niter.next.3, %unroll_iter
  br i1 %niter.ncmp.3, label %for.cond34.i.preheader.loopexit.unr-lcssa, label %for.cond6.i.preheader.us, !llvm.loop !32

for.cond34.i.preheader.loopexit.unr-lcssa:        ; preds = %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.3, %for.cond6.i.preheader.us.preheader
  %last.i.sroa.11.1.lcssa.lcssa.ph = phi <4 x i32> [ poison, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.11.1.3, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.3 ]
  %last.i.sroa.8.1.lcssa.lcssa.ph = phi <4 x i32> [ poison, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.8.1.3, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.3 ]
  %last.i.sroa.5.1.lcssa.lcssa.ph = phi <4 x i32> [ poison, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.5.1.3, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.3 ]
  %last.i.sroa.0.1.lcssa.lcssa.ph = phi <4 x i32> [ poison, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.0.1.3, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.3 ]
  %last.i.sroa.11.0.unr = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.11.1.3, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.3 ]
  %last.i.sroa.8.0.unr = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.8.1.3, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.3 ]
  %last.i.sroa.5.0.unr = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.5.1.3, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.3 ]
  %last.i.sroa.0.0.unr = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.0.1.3, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.3 ]
  %lcmp.mod.not = icmp eq i32 %xtraiter, 0
  br i1 %lcmp.mod.not, label %for.cond34.i.preheader, label %for.cond6.i.preheader.us.epil

for.cond6.i.preheader.us.epil:                    ; preds = %for.cond34.i.preheader.loopexit.unr-lcssa, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.epil
  %last.i.sroa.11.0.epil = phi <4 x i32> [ %last.i.sroa.11.1.epil, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.epil ], [ %last.i.sroa.11.0.unr, %for.cond34.i.preheader.loopexit.unr-lcssa ]
  %last.i.sroa.8.0.epil = phi <4 x i32> [ %last.i.sroa.8.1.epil, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.epil ], [ %last.i.sroa.8.0.unr, %for.cond34.i.preheader.loopexit.unr-lcssa ]
  %last.i.sroa.5.0.epil = phi <4 x i32> [ %last.i.sroa.5.1.epil, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.epil ], [ %last.i.sroa.5.0.unr, %for.cond34.i.preheader.loopexit.unr-lcssa ]
  %last.i.sroa.0.0.epil = phi <4 x i32> [ %last.i.sroa.0.1.epil, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.epil ], [ %last.i.sroa.0.0.unr, %for.cond34.i.preheader.loopexit.unr-lcssa ]
  %epil.iter = phi i32 [ %epil.iter.next, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.epil ], [ 0, %for.cond34.i.preheader.loopexit.unr-lcssa ]
  br label %for.cond11.i.preheader.us.epil

for.cond11.i.preheader.us.epil:                   ; preds = %if.end.i.us.3.epil, %for.cond6.i.preheader.us.epil
  %last.i.sroa.11.2.epil = phi <4 x i32> [ %last.i.sroa.11.0.epil, %for.cond6.i.preheader.us.epil ], [ %last.i.sroa.11.1.epil, %if.end.i.us.3.epil ]
  %last.i.sroa.8.2.epil = phi <4 x i32> [ %last.i.sroa.8.0.epil, %for.cond6.i.preheader.us.epil ], [ %last.i.sroa.8.1.epil, %if.end.i.us.3.epil ]
  %last.i.sroa.5.2.epil = phi <4 x i32> [ %last.i.sroa.5.0.epil, %for.cond6.i.preheader.us.epil ], [ %last.i.sroa.5.1.epil, %if.end.i.us.3.epil ]
  %last.i.sroa.0.2.epil = phi <4 x i32> [ %last.i.sroa.0.0.epil, %for.cond6.i.preheader.us.epil ], [ %last.i.sroa.0.1.epil, %if.end.i.us.3.epil ]
  %base.0.i49.us.epil = phi i32 [ 0, %for.cond6.i.preheader.us.epil ], [ %add28.i.us.epil, %if.end.i.us.3.epil ]
  %add.i.us.epil = add i32 %base.0.i49.us.epil, %5
  %cmp18.i.us.epil = icmp ult i32 %add.i.us.epil, %per_cta
  br i1 %cmp18.i.us.epil, label %if.then.i.us.epil, label %if.end.i.us.epil

if.then.i.us.epil:                                ; preds = %for.cond11.i.preheader.us.epil
  %add19.i.us.epil = add i32 %add.i.us.epil, %mul.i
  %idxprom20.i.us.epil = zext i32 %add19.i.us.epil to i64
  %arrayidx21.i.us.epil = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.epil
  %23 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.epil, align 16, !tbaa !27
  br label %if.end.i.us.epil

if.end.i.us.epil:                                 ; preds = %if.then.i.us.epil, %for.cond11.i.preheader.us.epil
  %last.i.sroa.0.1.epil = phi <4 x i32> [ %23, %if.then.i.us.epil ], [ %last.i.sroa.0.2.epil, %for.cond11.i.preheader.us.epil ]
  %add17.i.us.1.epil = add i32 %add.i.us.epil, 128
  %cmp18.i.us.1.epil = icmp ult i32 %add17.i.us.1.epil, %per_cta
  br i1 %cmp18.i.us.1.epil, label %if.then.i.us.1.epil, label %if.end.i.us.1.epil

if.then.i.us.1.epil:                              ; preds = %if.end.i.us.epil
  %add19.i.us.1.epil = add i32 %add17.i.us.1.epil, %mul.i
  %idxprom20.i.us.1.epil = zext i32 %add19.i.us.1.epil to i64
  %arrayidx21.i.us.1.epil = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.1.epil
  %24 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.1.epil, align 16, !tbaa !27
  br label %if.end.i.us.1.epil

if.end.i.us.1.epil:                               ; preds = %if.then.i.us.1.epil, %if.end.i.us.epil
  %last.i.sroa.5.1.epil = phi <4 x i32> [ %24, %if.then.i.us.1.epil ], [ %last.i.sroa.5.2.epil, %if.end.i.us.epil ]
  %add17.i.us.2.epil = add i32 %add.i.us.epil, 256
  %cmp18.i.us.2.epil = icmp ult i32 %add17.i.us.2.epil, %per_cta
  br i1 %cmp18.i.us.2.epil, label %if.then.i.us.2.epil, label %if.end.i.us.2.epil

if.then.i.us.2.epil:                              ; preds = %if.end.i.us.1.epil
  %add19.i.us.2.epil = add i32 %add17.i.us.2.epil, %mul.i
  %idxprom20.i.us.2.epil = zext i32 %add19.i.us.2.epil to i64
  %arrayidx21.i.us.2.epil = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.2.epil
  %25 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.2.epil, align 16, !tbaa !27
  br label %if.end.i.us.2.epil

if.end.i.us.2.epil:                               ; preds = %if.then.i.us.2.epil, %if.end.i.us.1.epil
  %last.i.sroa.8.1.epil = phi <4 x i32> [ %25, %if.then.i.us.2.epil ], [ %last.i.sroa.8.2.epil, %if.end.i.us.1.epil ]
  %add17.i.us.3.epil = add i32 %add.i.us.epil, 384
  %cmp18.i.us.3.epil = icmp ult i32 %add17.i.us.3.epil, %per_cta
  br i1 %cmp18.i.us.3.epil, label %if.then.i.us.3.epil, label %if.end.i.us.3.epil

if.then.i.us.3.epil:                              ; preds = %if.end.i.us.2.epil
  %add19.i.us.3.epil = add i32 %add17.i.us.3.epil, %mul.i
  %idxprom20.i.us.3.epil = zext i32 %add19.i.us.3.epil to i64
  %arrayidx21.i.us.3.epil = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.3.epil
  %26 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.3.epil, align 16, !tbaa !27
  br label %if.end.i.us.3.epil

if.end.i.us.3.epil:                               ; preds = %if.then.i.us.3.epil, %if.end.i.us.2.epil
  %last.i.sroa.11.1.epil = phi <4 x i32> [ %26, %if.then.i.us.3.epil ], [ %last.i.sroa.11.2.epil, %if.end.i.us.2.epil ]
  %add28.i.us.epil = add i32 %base.0.i49.us.epil, 512
  %cmp7.i.us.epil = icmp ult i32 %add28.i.us.epil, %per_cta
  br i1 %cmp7.i.us.epil, label %for.cond11.i.preheader.us.epil, label %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.epil, !llvm.loop !30

for.cond6.i.for.cond.cleanup8.i_crit_edge.us.epil: ; preds = %if.end.i.us.3.epil
  %epil.iter.next = add i32 %epil.iter, 1
  %epil.iter.cmp.not = icmp eq i32 %epil.iter.next, %xtraiter
  br i1 %epil.iter.cmp.not, label %for.cond34.i.preheader, label %for.cond6.i.preheader.us.epil, !llvm.loop !33

for.cond34.i.preheader:                           ; preds = %for.cond34.i.preheader.loopexit.unr-lcssa, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.epil, %for.cond6.i.preheader.lr.ph, %if.end10.for.cond34.i.preheader_crit_edge
  %.pre-phi = phi i32 [ %.pre, %if.end10.for.cond34.i.preheader_crit_edge ], [ %5, %for.cond6.i.preheader.lr.ph ], [ %5, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.epil ], [ %5, %for.cond34.i.preheader.loopexit.unr-lcssa ]
  %last.i.sroa.11.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.11.1.lcssa.lcssa.ph, %for.cond34.i.preheader.loopexit.unr-lcssa ], [ %last.i.sroa.11.1.epil, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.epil ]
  %last.i.sroa.8.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.8.1.lcssa.lcssa.ph, %for.cond34.i.preheader.loopexit.unr-lcssa ], [ %last.i.sroa.8.1.epil, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.epil ]
  %last.i.sroa.5.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.5.1.lcssa.lcssa.ph, %for.cond34.i.preheader.loopexit.unr-lcssa ], [ %last.i.sroa.5.1.epil, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.epil ]
  %last.i.sroa.0.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.0.1.lcssa.lcssa.ph, %for.cond34.i.preheader.loopexit.unr-lcssa ], [ %last.i.sroa.0.1.epil, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.epil ]
  %xor.i.1 = xor <4 x i32> %last.i.sroa.5.3, %last.i.sroa.0.3
  %xor.i.2 = xor <4 x i32> %last.i.sroa.8.3, %xor.i.1
  %xor.i.3 = xor <4 x i32> %last.i.sroa.11.3, %xor.i.2
  %mul44.i = shl i32 %4, 7
  %add46.i = add i32 %mul44.i, %.pre-phi
  %idxprom47.i = zext i32 %add46.i to i64
  %arrayidx48.i = getelementptr inbounds <4 x i32>, ptr addrspace(1) %output.coerce, i64 %idxprom47.i
  store <4 x i32> %xor.i.3, ptr addrspace(1) %arrayidx48.i, align 16, !tbaa !27
  br i1 %cmp.not, label %if.end20, label %if.then12

if.then12:                                        ; preds = %for.cond34.i.preheader
  fence syncscope("block") release
  tail call void @llvm.mxc.barrier()
  fence syncscope("block") acquire
  %cmp14 = icmp eq i32 %.pre-phi, 0
  br i1 %cmp14, label %if.then15, label %if.end20

if.then15:                                        ; preds = %if.then12
  %add.ptr16 = getelementptr inbounds i8, ptr addrspace(1) %overlap.coerce, i64 12
  %27 = atomicrmw add ptr addrspace(1) %add.ptr16, i32 1 syncscope("device-one-as") monotonic, align 4, !argrelate !31
  %28 = atomicrmw sub ptr addrspace(1) %overlap.coerce, i32 1 syncscope("device-one-as") monotonic, align 4, !argrelate !31
  br label %if.end20

if.end20:                                         ; preds = %if.then12, %if.then15, %for.cond34.i.preheader
  ret void
}

; Function Attrs: mustprogress nofree nosync nounwind speculatable willreturn memory(none)
declare i1 @llvm.mxc.is.private(ptr nocapture) #5

; Function Attrs: convergent mustprogress nounwind willreturn
declare void @llvm.mxc.barrier() #8

; Function Attrs: mustprogress nofree norecurse nounwind memory(argmem: readwrite, inaccessiblemem: readwrite)
define protected metaxgpu_kernel void @_Z12prewarm_readILi128ELi8EEvPVKDv4_jPS0_j(ptr addrspace(1) noundef %input.coerce, ptr addrspace(1) nocapture noundef writeonly %output.coerce, i32 noundef %per_cta) local_unnamed_addr #6 comdat {
entry:
  %0 = tail call noundef range(i32 0, 2147483647) i32 @llvm.mxc.block.id.x(), !range !15
  %mul.i = mul i32 %0, %per_cta
  %cmp7.i5.not = icmp eq i32 %per_cta, 0
  %.pre = tail call noundef range(i32 0, 1024) i32 @llvm.mxc.thread.id.x(), !range !26
  br i1 %cmp7.i5.not, label %for.cond34.i.preheader, label %for.cond11.i.preheader

for.cond11.i.preheader:                           ; preds = %entry, %if.end.i.7
  %last.i.sroa.23.0 = phi <4 x i32> [ %last.i.sroa.23.2, %if.end.i.7 ], [ zeroinitializer, %entry ]
  %last.i.sroa.20.0 = phi <4 x i32> [ %last.i.sroa.20.2, %if.end.i.7 ], [ zeroinitializer, %entry ]
  %last.i.sroa.17.0 = phi <4 x i32> [ %last.i.sroa.17.2, %if.end.i.7 ], [ zeroinitializer, %entry ]
  %last.i.sroa.14.0 = phi <4 x i32> [ %last.i.sroa.14.2, %if.end.i.7 ], [ zeroinitializer, %entry ]
  %last.i.sroa.11.0 = phi <4 x i32> [ %last.i.sroa.11.2, %if.end.i.7 ], [ zeroinitializer, %entry ]
  %last.i.sroa.8.0 = phi <4 x i32> [ %last.i.sroa.8.2, %if.end.i.7 ], [ zeroinitializer, %entry ]
  %last.i.sroa.5.0 = phi <4 x i32> [ %last.i.sroa.5.2, %if.end.i.7 ], [ zeroinitializer, %entry ]
  %last.i.sroa.0.0 = phi <4 x i32> [ %last.i.sroa.0.2, %if.end.i.7 ], [ zeroinitializer, %entry ]
  %base.0.i6 = phi i32 [ %add28.i, %if.end.i.7 ], [ 0, %entry ]
  %add.i = or disjoint i32 %base.0.i6, %.pre
  %cmp18.i = icmp ult i32 %add.i, %per_cta
  br i1 %cmp18.i, label %if.then.i, label %if.end.i

for.cond34.i.preheader.loopexit:                  ; preds = %if.end.i.7
  %1 = xor <4 x i32> %last.i.sroa.5.2, %last.i.sroa.0.2
  %2 = xor <4 x i32> %last.i.sroa.8.2, %1
  %3 = xor <4 x i32> %last.i.sroa.11.2, %2
  %4 = xor <4 x i32> %last.i.sroa.14.2, %3
  %5 = xor <4 x i32> %last.i.sroa.17.2, %4
  %6 = xor <4 x i32> %last.i.sroa.20.2, %5
  %7 = xor <4 x i32> %last.i.sroa.23.2, %6
  br label %for.cond34.i.preheader

for.cond34.i.preheader:                           ; preds = %entry, %for.cond34.i.preheader.loopexit
  %xor.i.7 = phi <4 x i32> [ %7, %for.cond34.i.preheader.loopexit ], [ zeroinitializer, %entry ]
  %mul44.i = shl i32 %0, 7
  %add46.i = add i32 %mul44.i, %.pre
  %idxprom47.i = zext i32 %add46.i to i64
  %arrayidx48.i = getelementptr inbounds <4 x i32>, ptr addrspace(1) %output.coerce, i64 %idxprom47.i
  store <4 x i32> %xor.i.7, ptr addrspace(1) %arrayidx48.i, align 16, !tbaa !27
  ret void

if.then.i:                                        ; preds = %for.cond11.i.preheader
  %add19.i = add i32 %add.i, %mul.i
  %idxprom20.i = zext i32 %add19.i to i64
  %arrayidx21.i = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i
  %8 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i, align 16, !tbaa !27
  br label %if.end.i

if.end.i:                                         ; preds = %if.then.i, %for.cond11.i.preheader
  %last.i.sroa.0.2 = phi <4 x i32> [ %8, %if.then.i ], [ %last.i.sroa.0.0, %for.cond11.i.preheader ]
  %add17.i.1 = add i32 %add.i, 128
  %cmp18.i.1 = icmp ult i32 %add17.i.1, %per_cta
  br i1 %cmp18.i.1, label %if.then.i.1, label %if.end.i.1

if.then.i.1:                                      ; preds = %if.end.i
  %add19.i.1 = add i32 %add17.i.1, %mul.i
  %idxprom20.i.1 = zext i32 %add19.i.1 to i64
  %arrayidx21.i.1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.1
  %9 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.1, align 16, !tbaa !27
  br label %if.end.i.1

if.end.i.1:                                       ; preds = %if.then.i.1, %if.end.i
  %last.i.sroa.5.2 = phi <4 x i32> [ %9, %if.then.i.1 ], [ %last.i.sroa.5.0, %if.end.i ]
  %add17.i.2 = add i32 %add.i, 256
  %cmp18.i.2 = icmp ult i32 %add17.i.2, %per_cta
  br i1 %cmp18.i.2, label %if.then.i.2, label %if.end.i.2

if.then.i.2:                                      ; preds = %if.end.i.1
  %add19.i.2 = add i32 %add17.i.2, %mul.i
  %idxprom20.i.2 = zext i32 %add19.i.2 to i64
  %arrayidx21.i.2 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.2
  %10 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.2, align 16, !tbaa !27
  br label %if.end.i.2

if.end.i.2:                                       ; preds = %if.then.i.2, %if.end.i.1
  %last.i.sroa.8.2 = phi <4 x i32> [ %10, %if.then.i.2 ], [ %last.i.sroa.8.0, %if.end.i.1 ]
  %add17.i.3 = add i32 %add.i, 384
  %cmp18.i.3 = icmp ult i32 %add17.i.3, %per_cta
  br i1 %cmp18.i.3, label %if.then.i.3, label %if.end.i.3

if.then.i.3:                                      ; preds = %if.end.i.2
  %add19.i.3 = add i32 %add17.i.3, %mul.i
  %idxprom20.i.3 = zext i32 %add19.i.3 to i64
  %arrayidx21.i.3 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.3
  %11 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.3, align 16, !tbaa !27
  br label %if.end.i.3

if.end.i.3:                                       ; preds = %if.then.i.3, %if.end.i.2
  %last.i.sroa.11.2 = phi <4 x i32> [ %11, %if.then.i.3 ], [ %last.i.sroa.11.0, %if.end.i.2 ]
  %add17.i.4 = add i32 %add.i, 512
  %cmp18.i.4 = icmp ult i32 %add17.i.4, %per_cta
  br i1 %cmp18.i.4, label %if.then.i.4, label %if.end.i.4

if.then.i.4:                                      ; preds = %if.end.i.3
  %add19.i.4 = add i32 %add17.i.4, %mul.i
  %idxprom20.i.4 = zext i32 %add19.i.4 to i64
  %arrayidx21.i.4 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.4
  %12 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.4, align 16, !tbaa !27
  br label %if.end.i.4

if.end.i.4:                                       ; preds = %if.then.i.4, %if.end.i.3
  %last.i.sroa.14.2 = phi <4 x i32> [ %12, %if.then.i.4 ], [ %last.i.sroa.14.0, %if.end.i.3 ]
  %add17.i.5 = add i32 %add.i, 640
  %cmp18.i.5 = icmp ult i32 %add17.i.5, %per_cta
  br i1 %cmp18.i.5, label %if.then.i.5, label %if.end.i.5

if.then.i.5:                                      ; preds = %if.end.i.4
  %add19.i.5 = add i32 %add17.i.5, %mul.i
  %idxprom20.i.5 = zext i32 %add19.i.5 to i64
  %arrayidx21.i.5 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.5
  %13 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.5, align 16, !tbaa !27
  br label %if.end.i.5

if.end.i.5:                                       ; preds = %if.then.i.5, %if.end.i.4
  %last.i.sroa.17.2 = phi <4 x i32> [ %13, %if.then.i.5 ], [ %last.i.sroa.17.0, %if.end.i.4 ]
  %add17.i.6 = add i32 %add.i, 768
  %cmp18.i.6 = icmp ult i32 %add17.i.6, %per_cta
  br i1 %cmp18.i.6, label %if.then.i.6, label %if.end.i.6

if.then.i.6:                                      ; preds = %if.end.i.5
  %add19.i.6 = add i32 %add17.i.6, %mul.i
  %idxprom20.i.6 = zext i32 %add19.i.6 to i64
  %arrayidx21.i.6 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.6
  %14 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.6, align 16, !tbaa !27
  br label %if.end.i.6

if.end.i.6:                                       ; preds = %if.then.i.6, %if.end.i.5
  %last.i.sroa.20.2 = phi <4 x i32> [ %14, %if.then.i.6 ], [ %last.i.sroa.20.0, %if.end.i.5 ]
  %add17.i.7 = add i32 %add.i, 896
  %cmp18.i.7 = icmp ult i32 %add17.i.7, %per_cta
  br i1 %cmp18.i.7, label %if.then.i.7, label %if.end.i.7

if.then.i.7:                                      ; preds = %if.end.i.6
  %add19.i.7 = add i32 %add17.i.7, %mul.i
  %idxprom20.i.7 = zext i32 %add19.i.7 to i64
  %arrayidx21.i.7 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.7
  %15 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.7, align 16, !tbaa !27
  br label %if.end.i.7

if.end.i.7:                                       ; preds = %if.then.i.7, %if.end.i.6
  %last.i.sroa.23.2 = phi <4 x i32> [ %15, %if.then.i.7 ], [ %last.i.sroa.23.0, %if.end.i.6 ]
  %add28.i = add i32 %base.0.i6, 1024
  %cmp7.i = icmp ult i32 %add28.i, %per_cta
  br i1 %cmp7.i, label %for.cond11.i.preheader, label %for.cond34.i.preheader.loopexit, !llvm.loop !35
}

; Function Attrs: convergent mustprogress norecurse nounwind
define protected metaxgpu_kernel void @_Z12ceiling_readILi128ELi8EEvPVKDv4_jPS0_jjPj(ptr addrspace(1) noundef %input.coerce, ptr addrspace(1) nocapture noundef writeonly %output.coerce, i32 noundef %per_cta, i32 noundef %repeats, ptr addrspace(1) noundef %overlap.coerce) local_unnamed_addr #7 comdat {
entry:
  %cmp.not = icmp eq ptr addrspace(1) %overlap.coerce, null
  br i1 %cmp.not, label %if.end10, label %if.then

if.then:                                          ; preds = %entry
  %0 = tail call noundef range(i32 0, 1024) i32 @llvm.mxc.thread.id.x(), !range !26
  %cmp4 = icmp eq i32 %0, 0
  br i1 %cmp4, label %if.end.i27, label %if.end

if.end.i27:                                       ; preds = %if.then
  %1 = atomicrmw add ptr addrspace(1) %overlap.coerce, i32 1 syncscope("device-one-as") monotonic, align 4, !argrelate !31
  %add = add i32 %1, 1
  %add.ptr = getelementptr inbounds i8, ptr addrspace(1) %overlap.coerce, i64 4
  %2 = atomicrmw umax ptr addrspace(1) %add.ptr, i32 %add syncscope("device-one-as") monotonic, align 4, !argrelate !31
  %add.ptr8 = getelementptr inbounds i8, ptr addrspace(1) %overlap.coerce, i64 8
  %3 = atomicrmw add ptr addrspace(1) %add.ptr8, i32 1 syncscope("device-one-as") monotonic, align 4, !argrelate !31
  br label %if.end

if.end:                                           ; preds = %if.end.i27, %if.then
  fence syncscope("block") release
  tail call void @llvm.mxc.barrier()
  fence syncscope("block") acquire
  br label %if.end10

if.end10:                                         ; preds = %if.end, %entry
  %4 = tail call noundef range(i32 0, 2147483647) i32 @llvm.mxc.block.id.x(), !range !15
  %mul.i = mul i32 %4, %per_cta
  %cmp2.i50.not = icmp eq i32 %repeats, 0
  br i1 %cmp2.i50.not, label %for.cond34.i.preheader, label %for.cond6.i.preheader.lr.ph

for.cond6.i.preheader.lr.ph:                      ; preds = %if.end10
  %cmp7.i48.not = icmp eq i32 %per_cta, 0
  %5 = tail call range(i32 0, 1024) i32 @llvm.mxc.thread.id.x(), !range !26
  br i1 %cmp7.i48.not, label %for.cond34.i.preheader, label %for.cond6.i.preheader.us.preheader

for.cond6.i.preheader.us.preheader:               ; preds = %for.cond6.i.preheader.lr.ph
  %xtraiter = and i32 %repeats, 1
  %6 = icmp eq i32 %repeats, 1
  br i1 %6, label %for.cond34.i.preheader.loopexit.unr-lcssa, label %for.cond6.i.preheader.us.preheader.new

for.cond6.i.preheader.us.preheader.new:           ; preds = %for.cond6.i.preheader.us.preheader
  %unroll_iter = and i32 %repeats, -2
  br label %for.cond6.i.preheader.us

for.cond6.i.preheader.us:                         ; preds = %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1, %for.cond6.i.preheader.us.preheader.new
  %last.i.sroa.23.0 = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader.new ], [ %last.i.sroa.23.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.20.0 = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader.new ], [ %last.i.sroa.20.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.17.0 = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader.new ], [ %last.i.sroa.17.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.14.0 = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader.new ], [ %last.i.sroa.14.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.11.0 = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader.new ], [ %last.i.sroa.11.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.8.0 = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader.new ], [ %last.i.sroa.8.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.5.0 = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader.new ], [ %last.i.sroa.5.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.0.0 = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader.new ], [ %last.i.sroa.0.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %niter = phi i32 [ 0, %for.cond6.i.preheader.us.preheader.new ], [ %niter.next.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  br label %for.cond11.i.preheader.us

if.then.i.us:                                     ; preds = %for.cond11.i.preheader.us
  %add19.i.us = add i32 %add.i.us, %mul.i
  %idxprom20.i.us = zext i32 %add19.i.us to i64
  %arrayidx21.i.us = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us
  %7 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us, align 16, !tbaa !27
  br label %if.end.i.us

if.end.i.us:                                      ; preds = %if.then.i.us, %for.cond11.i.preheader.us
  %last.i.sroa.0.1 = phi <4 x i32> [ %7, %if.then.i.us ], [ %last.i.sroa.0.2, %for.cond11.i.preheader.us ]
  %add17.i.us.1 = add i32 %add.i.us, 128
  %cmp18.i.us.1 = icmp ult i32 %add17.i.us.1, %per_cta
  br i1 %cmp18.i.us.1, label %if.then.i.us.1, label %if.end.i.us.1

if.then.i.us.1:                                   ; preds = %if.end.i.us
  %add19.i.us.1 = add i32 %add17.i.us.1, %mul.i
  %idxprom20.i.us.1 = zext i32 %add19.i.us.1 to i64
  %arrayidx21.i.us.1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.1
  %8 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.1, align 16, !tbaa !27
  br label %if.end.i.us.1

if.end.i.us.1:                                    ; preds = %if.then.i.us.1, %if.end.i.us
  %last.i.sroa.5.1 = phi <4 x i32> [ %8, %if.then.i.us.1 ], [ %last.i.sroa.5.2, %if.end.i.us ]
  %add17.i.us.2 = add i32 %add.i.us, 256
  %cmp18.i.us.2 = icmp ult i32 %add17.i.us.2, %per_cta
  br i1 %cmp18.i.us.2, label %if.then.i.us.2, label %if.end.i.us.2

if.then.i.us.2:                                   ; preds = %if.end.i.us.1
  %add19.i.us.2 = add i32 %add17.i.us.2, %mul.i
  %idxprom20.i.us.2 = zext i32 %add19.i.us.2 to i64
  %arrayidx21.i.us.2 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.2
  %9 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.2, align 16, !tbaa !27
  br label %if.end.i.us.2

if.end.i.us.2:                                    ; preds = %if.then.i.us.2, %if.end.i.us.1
  %last.i.sroa.8.1 = phi <4 x i32> [ %9, %if.then.i.us.2 ], [ %last.i.sroa.8.2, %if.end.i.us.1 ]
  %add17.i.us.3 = add i32 %add.i.us, 384
  %cmp18.i.us.3 = icmp ult i32 %add17.i.us.3, %per_cta
  br i1 %cmp18.i.us.3, label %if.then.i.us.3, label %if.end.i.us.3

if.then.i.us.3:                                   ; preds = %if.end.i.us.2
  %add19.i.us.3 = add i32 %add17.i.us.3, %mul.i
  %idxprom20.i.us.3 = zext i32 %add19.i.us.3 to i64
  %arrayidx21.i.us.3 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.3
  %10 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.3, align 16, !tbaa !27
  br label %if.end.i.us.3

if.end.i.us.3:                                    ; preds = %if.then.i.us.3, %if.end.i.us.2
  %last.i.sroa.11.1 = phi <4 x i32> [ %10, %if.then.i.us.3 ], [ %last.i.sroa.11.2, %if.end.i.us.2 ]
  %add17.i.us.4 = add i32 %add.i.us, 512
  %cmp18.i.us.4 = icmp ult i32 %add17.i.us.4, %per_cta
  br i1 %cmp18.i.us.4, label %if.then.i.us.4, label %if.end.i.us.4

if.then.i.us.4:                                   ; preds = %if.end.i.us.3
  %add19.i.us.4 = add i32 %add17.i.us.4, %mul.i
  %idxprom20.i.us.4 = zext i32 %add19.i.us.4 to i64
  %arrayidx21.i.us.4 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.4
  %11 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.4, align 16, !tbaa !27
  br label %if.end.i.us.4

if.end.i.us.4:                                    ; preds = %if.then.i.us.4, %if.end.i.us.3
  %last.i.sroa.14.1 = phi <4 x i32> [ %11, %if.then.i.us.4 ], [ %last.i.sroa.14.2, %if.end.i.us.3 ]
  %add17.i.us.5 = add i32 %add.i.us, 640
  %cmp18.i.us.5 = icmp ult i32 %add17.i.us.5, %per_cta
  br i1 %cmp18.i.us.5, label %if.then.i.us.5, label %if.end.i.us.5

if.then.i.us.5:                                   ; preds = %if.end.i.us.4
  %add19.i.us.5 = add i32 %add17.i.us.5, %mul.i
  %idxprom20.i.us.5 = zext i32 %add19.i.us.5 to i64
  %arrayidx21.i.us.5 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.5
  %12 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.5, align 16, !tbaa !27
  br label %if.end.i.us.5

if.end.i.us.5:                                    ; preds = %if.then.i.us.5, %if.end.i.us.4
  %last.i.sroa.17.1 = phi <4 x i32> [ %12, %if.then.i.us.5 ], [ %last.i.sroa.17.2, %if.end.i.us.4 ]
  %add17.i.us.6 = add i32 %add.i.us, 768
  %cmp18.i.us.6 = icmp ult i32 %add17.i.us.6, %per_cta
  br i1 %cmp18.i.us.6, label %if.then.i.us.6, label %if.end.i.us.6

if.then.i.us.6:                                   ; preds = %if.end.i.us.5
  %add19.i.us.6 = add i32 %add17.i.us.6, %mul.i
  %idxprom20.i.us.6 = zext i32 %add19.i.us.6 to i64
  %arrayidx21.i.us.6 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.6
  %13 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.6, align 16, !tbaa !27
  br label %if.end.i.us.6

if.end.i.us.6:                                    ; preds = %if.then.i.us.6, %if.end.i.us.5
  %last.i.sroa.20.1 = phi <4 x i32> [ %13, %if.then.i.us.6 ], [ %last.i.sroa.20.2, %if.end.i.us.5 ]
  %add17.i.us.7 = add i32 %add.i.us, 896
  %cmp18.i.us.7 = icmp ult i32 %add17.i.us.7, %per_cta
  br i1 %cmp18.i.us.7, label %if.then.i.us.7, label %if.end.i.us.7

if.then.i.us.7:                                   ; preds = %if.end.i.us.6
  %add19.i.us.7 = add i32 %add17.i.us.7, %mul.i
  %idxprom20.i.us.7 = zext i32 %add19.i.us.7 to i64
  %arrayidx21.i.us.7 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.7
  %14 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.7, align 16, !tbaa !27
  br label %if.end.i.us.7

if.end.i.us.7:                                    ; preds = %if.then.i.us.7, %if.end.i.us.6
  %last.i.sroa.23.1 = phi <4 x i32> [ %14, %if.then.i.us.7 ], [ %last.i.sroa.23.2, %if.end.i.us.6 ]
  %add28.i.us = add i32 %base.0.i49.us, 1024
  %cmp7.i.us = icmp ult i32 %add28.i.us, %per_cta
  br i1 %cmp7.i.us, label %for.cond11.i.preheader.us, label %for.cond11.i.preheader.us.1, !llvm.loop !35

for.cond11.i.preheader.us:                        ; preds = %for.cond6.i.preheader.us, %if.end.i.us.7
  %last.i.sroa.23.2 = phi <4 x i32> [ %last.i.sroa.23.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.23.1, %if.end.i.us.7 ]
  %last.i.sroa.20.2 = phi <4 x i32> [ %last.i.sroa.20.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.20.1, %if.end.i.us.7 ]
  %last.i.sroa.17.2 = phi <4 x i32> [ %last.i.sroa.17.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.17.1, %if.end.i.us.7 ]
  %last.i.sroa.14.2 = phi <4 x i32> [ %last.i.sroa.14.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.14.1, %if.end.i.us.7 ]
  %last.i.sroa.11.2 = phi <4 x i32> [ %last.i.sroa.11.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.11.1, %if.end.i.us.7 ]
  %last.i.sroa.8.2 = phi <4 x i32> [ %last.i.sroa.8.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.8.1, %if.end.i.us.7 ]
  %last.i.sroa.5.2 = phi <4 x i32> [ %last.i.sroa.5.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.5.1, %if.end.i.us.7 ]
  %last.i.sroa.0.2 = phi <4 x i32> [ %last.i.sroa.0.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.0.1, %if.end.i.us.7 ]
  %base.0.i49.us = phi i32 [ 0, %for.cond6.i.preheader.us ], [ %add28.i.us, %if.end.i.us.7 ]
  %add.i.us = or disjoint i32 %base.0.i49.us, %5
  %cmp18.i.us = icmp ult i32 %add.i.us, %per_cta
  br i1 %cmp18.i.us, label %if.then.i.us, label %if.end.i.us

for.cond11.i.preheader.us.1:                      ; preds = %if.end.i.us.7, %if.end.i.us.7.1
  %last.i.sroa.23.2.1 = phi <4 x i32> [ %last.i.sroa.23.1.1, %if.end.i.us.7.1 ], [ %last.i.sroa.23.1, %if.end.i.us.7 ]
  %last.i.sroa.20.2.1 = phi <4 x i32> [ %last.i.sroa.20.1.1, %if.end.i.us.7.1 ], [ %last.i.sroa.20.1, %if.end.i.us.7 ]
  %last.i.sroa.17.2.1 = phi <4 x i32> [ %last.i.sroa.17.1.1, %if.end.i.us.7.1 ], [ %last.i.sroa.17.1, %if.end.i.us.7 ]
  %last.i.sroa.14.2.1 = phi <4 x i32> [ %last.i.sroa.14.1.1, %if.end.i.us.7.1 ], [ %last.i.sroa.14.1, %if.end.i.us.7 ]
  %last.i.sroa.11.2.1 = phi <4 x i32> [ %last.i.sroa.11.1.1, %if.end.i.us.7.1 ], [ %last.i.sroa.11.1, %if.end.i.us.7 ]
  %last.i.sroa.8.2.1 = phi <4 x i32> [ %last.i.sroa.8.1.1, %if.end.i.us.7.1 ], [ %last.i.sroa.8.1, %if.end.i.us.7 ]
  %last.i.sroa.5.2.1 = phi <4 x i32> [ %last.i.sroa.5.1.1, %if.end.i.us.7.1 ], [ %last.i.sroa.5.1, %if.end.i.us.7 ]
  %last.i.sroa.0.2.1 = phi <4 x i32> [ %last.i.sroa.0.1.1, %if.end.i.us.7.1 ], [ %last.i.sroa.0.1, %if.end.i.us.7 ]
  %base.0.i49.us.1 = phi i32 [ %add28.i.us.1, %if.end.i.us.7.1 ], [ 0, %if.end.i.us.7 ]
  %add.i.us.1 = or disjoint i32 %base.0.i49.us.1, %5
  %cmp18.i.us.166 = icmp ult i32 %add.i.us.1, %per_cta
  br i1 %cmp18.i.us.166, label %if.then.i.us.170, label %if.end.i.us.171

if.then.i.us.170:                                 ; preds = %for.cond11.i.preheader.us.1
  %add19.i.us.167 = add i32 %add.i.us.1, %mul.i
  %idxprom20.i.us.168 = zext i32 %add19.i.us.167 to i64
  %arrayidx21.i.us.169 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.168
  %15 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.169, align 16, !tbaa !27
  br label %if.end.i.us.171

if.end.i.us.171:                                  ; preds = %if.then.i.us.170, %for.cond11.i.preheader.us.1
  %last.i.sroa.0.1.1 = phi <4 x i32> [ %15, %if.then.i.us.170 ], [ %last.i.sroa.0.2.1, %for.cond11.i.preheader.us.1 ]
  %add17.i.us.1.1 = add i32 %add.i.us.1, 128
  %cmp18.i.us.1.1 = icmp ult i32 %add17.i.us.1.1, %per_cta
  br i1 %cmp18.i.us.1.1, label %if.then.i.us.1.1, label %if.end.i.us.1.1

if.then.i.us.1.1:                                 ; preds = %if.end.i.us.171
  %add19.i.us.1.1 = add i32 %add17.i.us.1.1, %mul.i
  %idxprom20.i.us.1.1 = zext i32 %add19.i.us.1.1 to i64
  %arrayidx21.i.us.1.1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.1.1
  %16 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.1.1, align 16, !tbaa !27
  br label %if.end.i.us.1.1

if.end.i.us.1.1:                                  ; preds = %if.then.i.us.1.1, %if.end.i.us.171
  %last.i.sroa.5.1.1 = phi <4 x i32> [ %16, %if.then.i.us.1.1 ], [ %last.i.sroa.5.2.1, %if.end.i.us.171 ]
  %add17.i.us.2.1 = add i32 %add.i.us.1, 256
  %cmp18.i.us.2.1 = icmp ult i32 %add17.i.us.2.1, %per_cta
  br i1 %cmp18.i.us.2.1, label %if.then.i.us.2.1, label %if.end.i.us.2.1

if.then.i.us.2.1:                                 ; preds = %if.end.i.us.1.1
  %add19.i.us.2.1 = add i32 %add17.i.us.2.1, %mul.i
  %idxprom20.i.us.2.1 = zext i32 %add19.i.us.2.1 to i64
  %arrayidx21.i.us.2.1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.2.1
  %17 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.2.1, align 16, !tbaa !27
  br label %if.end.i.us.2.1

if.end.i.us.2.1:                                  ; preds = %if.then.i.us.2.1, %if.end.i.us.1.1
  %last.i.sroa.8.1.1 = phi <4 x i32> [ %17, %if.then.i.us.2.1 ], [ %last.i.sroa.8.2.1, %if.end.i.us.1.1 ]
  %add17.i.us.3.1 = add i32 %add.i.us.1, 384
  %cmp18.i.us.3.1 = icmp ult i32 %add17.i.us.3.1, %per_cta
  br i1 %cmp18.i.us.3.1, label %if.then.i.us.3.1, label %if.end.i.us.3.1

if.then.i.us.3.1:                                 ; preds = %if.end.i.us.2.1
  %add19.i.us.3.1 = add i32 %add17.i.us.3.1, %mul.i
  %idxprom20.i.us.3.1 = zext i32 %add19.i.us.3.1 to i64
  %arrayidx21.i.us.3.1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.3.1
  %18 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.3.1, align 16, !tbaa !27
  br label %if.end.i.us.3.1

if.end.i.us.3.1:                                  ; preds = %if.then.i.us.3.1, %if.end.i.us.2.1
  %last.i.sroa.11.1.1 = phi <4 x i32> [ %18, %if.then.i.us.3.1 ], [ %last.i.sroa.11.2.1, %if.end.i.us.2.1 ]
  %add17.i.us.4.1 = add i32 %add.i.us.1, 512
  %cmp18.i.us.4.1 = icmp ult i32 %add17.i.us.4.1, %per_cta
  br i1 %cmp18.i.us.4.1, label %if.then.i.us.4.1, label %if.end.i.us.4.1

if.then.i.us.4.1:                                 ; preds = %if.end.i.us.3.1
  %add19.i.us.4.1 = add i32 %add17.i.us.4.1, %mul.i
  %idxprom20.i.us.4.1 = zext i32 %add19.i.us.4.1 to i64
  %arrayidx21.i.us.4.1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.4.1
  %19 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.4.1, align 16, !tbaa !27
  br label %if.end.i.us.4.1

if.end.i.us.4.1:                                  ; preds = %if.then.i.us.4.1, %if.end.i.us.3.1
  %last.i.sroa.14.1.1 = phi <4 x i32> [ %19, %if.then.i.us.4.1 ], [ %last.i.sroa.14.2.1, %if.end.i.us.3.1 ]
  %add17.i.us.5.1 = add i32 %add.i.us.1, 640
  %cmp18.i.us.5.1 = icmp ult i32 %add17.i.us.5.1, %per_cta
  br i1 %cmp18.i.us.5.1, label %if.then.i.us.5.1, label %if.end.i.us.5.1

if.then.i.us.5.1:                                 ; preds = %if.end.i.us.4.1
  %add19.i.us.5.1 = add i32 %add17.i.us.5.1, %mul.i
  %idxprom20.i.us.5.1 = zext i32 %add19.i.us.5.1 to i64
  %arrayidx21.i.us.5.1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.5.1
  %20 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.5.1, align 16, !tbaa !27
  br label %if.end.i.us.5.1

if.end.i.us.5.1:                                  ; preds = %if.then.i.us.5.1, %if.end.i.us.4.1
  %last.i.sroa.17.1.1 = phi <4 x i32> [ %20, %if.then.i.us.5.1 ], [ %last.i.sroa.17.2.1, %if.end.i.us.4.1 ]
  %add17.i.us.6.1 = add i32 %add.i.us.1, 768
  %cmp18.i.us.6.1 = icmp ult i32 %add17.i.us.6.1, %per_cta
  br i1 %cmp18.i.us.6.1, label %if.then.i.us.6.1, label %if.end.i.us.6.1

if.then.i.us.6.1:                                 ; preds = %if.end.i.us.5.1
  %add19.i.us.6.1 = add i32 %add17.i.us.6.1, %mul.i
  %idxprom20.i.us.6.1 = zext i32 %add19.i.us.6.1 to i64
  %arrayidx21.i.us.6.1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.6.1
  %21 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.6.1, align 16, !tbaa !27
  br label %if.end.i.us.6.1

if.end.i.us.6.1:                                  ; preds = %if.then.i.us.6.1, %if.end.i.us.5.1
  %last.i.sroa.20.1.1 = phi <4 x i32> [ %21, %if.then.i.us.6.1 ], [ %last.i.sroa.20.2.1, %if.end.i.us.5.1 ]
  %add17.i.us.7.1 = add i32 %add.i.us.1, 896
  %cmp18.i.us.7.1 = icmp ult i32 %add17.i.us.7.1, %per_cta
  br i1 %cmp18.i.us.7.1, label %if.then.i.us.7.1, label %if.end.i.us.7.1

if.then.i.us.7.1:                                 ; preds = %if.end.i.us.6.1
  %add19.i.us.7.1 = add i32 %add17.i.us.7.1, %mul.i
  %idxprom20.i.us.7.1 = zext i32 %add19.i.us.7.1 to i64
  %arrayidx21.i.us.7.1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.7.1
  %22 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.7.1, align 16, !tbaa !27
  br label %if.end.i.us.7.1

if.end.i.us.7.1:                                  ; preds = %if.then.i.us.7.1, %if.end.i.us.6.1
  %last.i.sroa.23.1.1 = phi <4 x i32> [ %22, %if.then.i.us.7.1 ], [ %last.i.sroa.23.2.1, %if.end.i.us.6.1 ]
  %add28.i.us.1 = add i32 %base.0.i49.us.1, 1024
  %cmp7.i.us.1 = icmp ult i32 %add28.i.us.1, %per_cta
  br i1 %cmp7.i.us.1, label %for.cond11.i.preheader.us.1, label %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1, !llvm.loop !35

for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1:   ; preds = %if.end.i.us.7.1
  %niter.next.1 = add i32 %niter, 2
  %niter.ncmp.1 = icmp eq i32 %niter.next.1, %unroll_iter
  br i1 %niter.ncmp.1, label %for.cond34.i.preheader.loopexit.unr-lcssa, label %for.cond6.i.preheader.us, !llvm.loop !36

for.cond34.i.preheader.loopexit.unr-lcssa:        ; preds = %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1, %for.cond6.i.preheader.us.preheader
  %last.i.sroa.23.1.lcssa.lcssa.ph = phi <4 x i32> [ poison, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.23.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.20.1.lcssa.lcssa.ph = phi <4 x i32> [ poison, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.20.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.17.1.lcssa.lcssa.ph = phi <4 x i32> [ poison, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.17.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.14.1.lcssa.lcssa.ph = phi <4 x i32> [ poison, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.14.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.11.1.lcssa.lcssa.ph = phi <4 x i32> [ poison, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.11.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.8.1.lcssa.lcssa.ph = phi <4 x i32> [ poison, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.8.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.5.1.lcssa.lcssa.ph = phi <4 x i32> [ poison, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.5.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.0.1.lcssa.lcssa.ph = phi <4 x i32> [ poison, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.0.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.23.0.unr = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.23.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.20.0.unr = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.20.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.17.0.unr = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.17.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.14.0.unr = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.14.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.11.0.unr = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.11.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.8.0.unr = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.8.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.5.0.unr = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.5.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.0.0.unr = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.0.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %lcmp.mod.not = icmp eq i32 %xtraiter, 0
  br i1 %lcmp.mod.not, label %for.cond34.i.preheader, label %for.cond11.i.preheader.us.epil

for.cond11.i.preheader.us.epil:                   ; preds = %for.cond34.i.preheader.loopexit.unr-lcssa, %if.end.i.us.7.epil
  %last.i.sroa.23.2.epil = phi <4 x i32> [ %last.i.sroa.23.1.epil, %if.end.i.us.7.epil ], [ %last.i.sroa.23.0.unr, %for.cond34.i.preheader.loopexit.unr-lcssa ]
  %last.i.sroa.20.2.epil = phi <4 x i32> [ %last.i.sroa.20.1.epil, %if.end.i.us.7.epil ], [ %last.i.sroa.20.0.unr, %for.cond34.i.preheader.loopexit.unr-lcssa ]
  %last.i.sroa.17.2.epil = phi <4 x i32> [ %last.i.sroa.17.1.epil, %if.end.i.us.7.epil ], [ %last.i.sroa.17.0.unr, %for.cond34.i.preheader.loopexit.unr-lcssa ]
  %last.i.sroa.14.2.epil = phi <4 x i32> [ %last.i.sroa.14.1.epil, %if.end.i.us.7.epil ], [ %last.i.sroa.14.0.unr, %for.cond34.i.preheader.loopexit.unr-lcssa ]
  %last.i.sroa.11.2.epil = phi <4 x i32> [ %last.i.sroa.11.1.epil, %if.end.i.us.7.epil ], [ %last.i.sroa.11.0.unr, %for.cond34.i.preheader.loopexit.unr-lcssa ]
  %last.i.sroa.8.2.epil = phi <4 x i32> [ %last.i.sroa.8.1.epil, %if.end.i.us.7.epil ], [ %last.i.sroa.8.0.unr, %for.cond34.i.preheader.loopexit.unr-lcssa ]
  %last.i.sroa.5.2.epil = phi <4 x i32> [ %last.i.sroa.5.1.epil, %if.end.i.us.7.epil ], [ %last.i.sroa.5.0.unr, %for.cond34.i.preheader.loopexit.unr-lcssa ]
  %last.i.sroa.0.2.epil = phi <4 x i32> [ %last.i.sroa.0.1.epil, %if.end.i.us.7.epil ], [ %last.i.sroa.0.0.unr, %for.cond34.i.preheader.loopexit.unr-lcssa ]
  %base.0.i49.us.epil = phi i32 [ %add28.i.us.epil, %if.end.i.us.7.epil ], [ 0, %for.cond34.i.preheader.loopexit.unr-lcssa ]
  %add.i.us.epil = or disjoint i32 %base.0.i49.us.epil, %5
  %cmp18.i.us.epil = icmp ult i32 %add.i.us.epil, %per_cta
  br i1 %cmp18.i.us.epil, label %if.then.i.us.epil, label %if.end.i.us.epil

if.then.i.us.epil:                                ; preds = %for.cond11.i.preheader.us.epil
  %add19.i.us.epil = add i32 %add.i.us.epil, %mul.i
  %idxprom20.i.us.epil = zext i32 %add19.i.us.epil to i64
  %arrayidx21.i.us.epil = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.epil
  %23 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.epil, align 16, !tbaa !27
  br label %if.end.i.us.epil

if.end.i.us.epil:                                 ; preds = %if.then.i.us.epil, %for.cond11.i.preheader.us.epil
  %last.i.sroa.0.1.epil = phi <4 x i32> [ %23, %if.then.i.us.epil ], [ %last.i.sroa.0.2.epil, %for.cond11.i.preheader.us.epil ]
  %add17.i.us.1.epil = add i32 %add.i.us.epil, 128
  %cmp18.i.us.1.epil = icmp ult i32 %add17.i.us.1.epil, %per_cta
  br i1 %cmp18.i.us.1.epil, label %if.then.i.us.1.epil, label %if.end.i.us.1.epil

if.then.i.us.1.epil:                              ; preds = %if.end.i.us.epil
  %add19.i.us.1.epil = add i32 %add17.i.us.1.epil, %mul.i
  %idxprom20.i.us.1.epil = zext i32 %add19.i.us.1.epil to i64
  %arrayidx21.i.us.1.epil = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.1.epil
  %24 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.1.epil, align 16, !tbaa !27
  br label %if.end.i.us.1.epil

if.end.i.us.1.epil:                               ; preds = %if.then.i.us.1.epil, %if.end.i.us.epil
  %last.i.sroa.5.1.epil = phi <4 x i32> [ %24, %if.then.i.us.1.epil ], [ %last.i.sroa.5.2.epil, %if.end.i.us.epil ]
  %add17.i.us.2.epil = add i32 %add.i.us.epil, 256
  %cmp18.i.us.2.epil = icmp ult i32 %add17.i.us.2.epil, %per_cta
  br i1 %cmp18.i.us.2.epil, label %if.then.i.us.2.epil, label %if.end.i.us.2.epil

if.then.i.us.2.epil:                              ; preds = %if.end.i.us.1.epil
  %add19.i.us.2.epil = add i32 %add17.i.us.2.epil, %mul.i
  %idxprom20.i.us.2.epil = zext i32 %add19.i.us.2.epil to i64
  %arrayidx21.i.us.2.epil = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.2.epil
  %25 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.2.epil, align 16, !tbaa !27
  br label %if.end.i.us.2.epil

if.end.i.us.2.epil:                               ; preds = %if.then.i.us.2.epil, %if.end.i.us.1.epil
  %last.i.sroa.8.1.epil = phi <4 x i32> [ %25, %if.then.i.us.2.epil ], [ %last.i.sroa.8.2.epil, %if.end.i.us.1.epil ]
  %add17.i.us.3.epil = add i32 %add.i.us.epil, 384
  %cmp18.i.us.3.epil = icmp ult i32 %add17.i.us.3.epil, %per_cta
  br i1 %cmp18.i.us.3.epil, label %if.then.i.us.3.epil, label %if.end.i.us.3.epil

if.then.i.us.3.epil:                              ; preds = %if.end.i.us.2.epil
  %add19.i.us.3.epil = add i32 %add17.i.us.3.epil, %mul.i
  %idxprom20.i.us.3.epil = zext i32 %add19.i.us.3.epil to i64
  %arrayidx21.i.us.3.epil = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.3.epil
  %26 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.3.epil, align 16, !tbaa !27
  br label %if.end.i.us.3.epil

if.end.i.us.3.epil:                               ; preds = %if.then.i.us.3.epil, %if.end.i.us.2.epil
  %last.i.sroa.11.1.epil = phi <4 x i32> [ %26, %if.then.i.us.3.epil ], [ %last.i.sroa.11.2.epil, %if.end.i.us.2.epil ]
  %add17.i.us.4.epil = add i32 %add.i.us.epil, 512
  %cmp18.i.us.4.epil = icmp ult i32 %add17.i.us.4.epil, %per_cta
  br i1 %cmp18.i.us.4.epil, label %if.then.i.us.4.epil, label %if.end.i.us.4.epil

if.then.i.us.4.epil:                              ; preds = %if.end.i.us.3.epil
  %add19.i.us.4.epil = add i32 %add17.i.us.4.epil, %mul.i
  %idxprom20.i.us.4.epil = zext i32 %add19.i.us.4.epil to i64
  %arrayidx21.i.us.4.epil = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.4.epil
  %27 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.4.epil, align 16, !tbaa !27
  br label %if.end.i.us.4.epil

if.end.i.us.4.epil:                               ; preds = %if.then.i.us.4.epil, %if.end.i.us.3.epil
  %last.i.sroa.14.1.epil = phi <4 x i32> [ %27, %if.then.i.us.4.epil ], [ %last.i.sroa.14.2.epil, %if.end.i.us.3.epil ]
  %add17.i.us.5.epil = add i32 %add.i.us.epil, 640
  %cmp18.i.us.5.epil = icmp ult i32 %add17.i.us.5.epil, %per_cta
  br i1 %cmp18.i.us.5.epil, label %if.then.i.us.5.epil, label %if.end.i.us.5.epil

if.then.i.us.5.epil:                              ; preds = %if.end.i.us.4.epil
  %add19.i.us.5.epil = add i32 %add17.i.us.5.epil, %mul.i
  %idxprom20.i.us.5.epil = zext i32 %add19.i.us.5.epil to i64
  %arrayidx21.i.us.5.epil = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.5.epil
  %28 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.5.epil, align 16, !tbaa !27
  br label %if.end.i.us.5.epil

if.end.i.us.5.epil:                               ; preds = %if.then.i.us.5.epil, %if.end.i.us.4.epil
  %last.i.sroa.17.1.epil = phi <4 x i32> [ %28, %if.then.i.us.5.epil ], [ %last.i.sroa.17.2.epil, %if.end.i.us.4.epil ]
  %add17.i.us.6.epil = add i32 %add.i.us.epil, 768
  %cmp18.i.us.6.epil = icmp ult i32 %add17.i.us.6.epil, %per_cta
  br i1 %cmp18.i.us.6.epil, label %if.then.i.us.6.epil, label %if.end.i.us.6.epil

if.then.i.us.6.epil:                              ; preds = %if.end.i.us.5.epil
  %add19.i.us.6.epil = add i32 %add17.i.us.6.epil, %mul.i
  %idxprom20.i.us.6.epil = zext i32 %add19.i.us.6.epil to i64
  %arrayidx21.i.us.6.epil = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.6.epil
  %29 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.6.epil, align 16, !tbaa !27
  br label %if.end.i.us.6.epil

if.end.i.us.6.epil:                               ; preds = %if.then.i.us.6.epil, %if.end.i.us.5.epil
  %last.i.sroa.20.1.epil = phi <4 x i32> [ %29, %if.then.i.us.6.epil ], [ %last.i.sroa.20.2.epil, %if.end.i.us.5.epil ]
  %add17.i.us.7.epil = add i32 %add.i.us.epil, 896
  %cmp18.i.us.7.epil = icmp ult i32 %add17.i.us.7.epil, %per_cta
  br i1 %cmp18.i.us.7.epil, label %if.then.i.us.7.epil, label %if.end.i.us.7.epil

if.then.i.us.7.epil:                              ; preds = %if.end.i.us.6.epil
  %add19.i.us.7.epil = add i32 %add17.i.us.7.epil, %mul.i
  %idxprom20.i.us.7.epil = zext i32 %add19.i.us.7.epil to i64
  %arrayidx21.i.us.7.epil = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.7.epil
  %30 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.7.epil, align 16, !tbaa !27
  br label %if.end.i.us.7.epil

if.end.i.us.7.epil:                               ; preds = %if.then.i.us.7.epil, %if.end.i.us.6.epil
  %last.i.sroa.23.1.epil = phi <4 x i32> [ %30, %if.then.i.us.7.epil ], [ %last.i.sroa.23.2.epil, %if.end.i.us.6.epil ]
  %add28.i.us.epil = add i32 %base.0.i49.us.epil, 1024
  %cmp7.i.us.epil = icmp ult i32 %add28.i.us.epil, %per_cta
  br i1 %cmp7.i.us.epil, label %for.cond11.i.preheader.us.epil, label %for.cond34.i.preheader, !llvm.loop !35

for.cond34.i.preheader:                           ; preds = %for.cond34.i.preheader.loopexit.unr-lcssa, %if.end.i.us.7.epil, %for.cond6.i.preheader.lr.ph, %if.end10
  %last.i.sroa.23.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.23.1.lcssa.lcssa.ph, %for.cond34.i.preheader.loopexit.unr-lcssa ], [ %last.i.sroa.23.1.epil, %if.end.i.us.7.epil ]
  %last.i.sroa.20.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.20.1.lcssa.lcssa.ph, %for.cond34.i.preheader.loopexit.unr-lcssa ], [ %last.i.sroa.20.1.epil, %if.end.i.us.7.epil ]
  %last.i.sroa.17.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.17.1.lcssa.lcssa.ph, %for.cond34.i.preheader.loopexit.unr-lcssa ], [ %last.i.sroa.17.1.epil, %if.end.i.us.7.epil ]
  %last.i.sroa.14.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.14.1.lcssa.lcssa.ph, %for.cond34.i.preheader.loopexit.unr-lcssa ], [ %last.i.sroa.14.1.epil, %if.end.i.us.7.epil ]
  %last.i.sroa.11.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.11.1.lcssa.lcssa.ph, %for.cond34.i.preheader.loopexit.unr-lcssa ], [ %last.i.sroa.11.1.epil, %if.end.i.us.7.epil ]
  %last.i.sroa.8.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.8.1.lcssa.lcssa.ph, %for.cond34.i.preheader.loopexit.unr-lcssa ], [ %last.i.sroa.8.1.epil, %if.end.i.us.7.epil ]
  %last.i.sroa.5.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.5.1.lcssa.lcssa.ph, %for.cond34.i.preheader.loopexit.unr-lcssa ], [ %last.i.sroa.5.1.epil, %if.end.i.us.7.epil ]
  %last.i.sroa.0.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.0.1.lcssa.lcssa.ph, %for.cond34.i.preheader.loopexit.unr-lcssa ], [ %last.i.sroa.0.1.epil, %if.end.i.us.7.epil ]
  %xor.i.1 = xor <4 x i32> %last.i.sroa.5.3, %last.i.sroa.0.3
  %xor.i.2 = xor <4 x i32> %last.i.sroa.8.3, %xor.i.1
  %xor.i.3 = xor <4 x i32> %last.i.sroa.11.3, %xor.i.2
  %xor.i.4 = xor <4 x i32> %last.i.sroa.14.3, %xor.i.3
  %xor.i.5 = xor <4 x i32> %last.i.sroa.17.3, %xor.i.4
  %xor.i.6 = xor <4 x i32> %last.i.sroa.20.3, %xor.i.5
  %xor.i.7 = xor <4 x i32> %last.i.sroa.23.3, %xor.i.6
  %mul44.i = shl i32 %4, 7
  %31 = tail call noundef range(i32 0, 1024) i32 @llvm.mxc.thread.id.x(), !range !26
  %add46.i = add i32 %mul44.i, %31
  %idxprom47.i = zext i32 %add46.i to i64
  %arrayidx48.i = getelementptr inbounds <4 x i32>, ptr addrspace(1) %output.coerce, i64 %idxprom47.i
  store <4 x i32> %xor.i.7, ptr addrspace(1) %arrayidx48.i, align 16, !tbaa !27
  br i1 %cmp.not, label %if.end20, label %if.then12

if.then12:                                        ; preds = %for.cond34.i.preheader
  fence syncscope("block") release
  tail call void @llvm.mxc.barrier()
  fence syncscope("block") acquire
  %cmp14 = icmp eq i32 %31, 0
  br i1 %cmp14, label %if.then15, label %if.end20

if.then15:                                        ; preds = %if.then12
  %add.ptr16 = getelementptr inbounds i8, ptr addrspace(1) %overlap.coerce, i64 12
  %32 = atomicrmw add ptr addrspace(1) %add.ptr16, i32 1 syncscope("device-one-as") monotonic, align 4, !argrelate !31
  %33 = atomicrmw sub ptr addrspace(1) %overlap.coerce, i32 1 syncscope("device-one-as") monotonic, align 4, !argrelate !31
  br label %if.end20

if.end20:                                         ; preds = %if.then12, %if.then15, %for.cond34.i.preheader
  ret void
}

; Function Attrs: mustprogress nofree norecurse nounwind memory(argmem: readwrite, inaccessiblemem: readwrite)
define protected metaxgpu_kernel void @_Z12prewarm_readILi128ELi16EEvPVKDv4_jPS0_j(ptr addrspace(1) noundef %input.coerce, ptr addrspace(1) nocapture noundef writeonly %output.coerce, i32 noundef %per_cta) local_unnamed_addr #6 comdat {
entry:
  %0 = tail call noundef range(i32 0, 2147483647) i32 @llvm.mxc.block.id.x(), !range !15
  %mul.i = mul i32 %0, %per_cta
  %cmp7.i5.not = icmp eq i32 %per_cta, 0
  %.pre = tail call noundef range(i32 0, 1024) i32 @llvm.mxc.thread.id.x(), !range !26
  br i1 %cmp7.i5.not, label %for.cond34.i.preheader, label %for.cond11.i.preheader

for.cond11.i.preheader:                           ; preds = %entry, %if.end.i.15
  %last.i.sroa.47.0 = phi <4 x i32> [ %last.i.sroa.47.2, %if.end.i.15 ], [ zeroinitializer, %entry ]
  %last.i.sroa.44.0 = phi <4 x i32> [ %last.i.sroa.44.2, %if.end.i.15 ], [ zeroinitializer, %entry ]
  %last.i.sroa.41.0 = phi <4 x i32> [ %last.i.sroa.41.2, %if.end.i.15 ], [ zeroinitializer, %entry ]
  %last.i.sroa.38.0 = phi <4 x i32> [ %last.i.sroa.38.2, %if.end.i.15 ], [ zeroinitializer, %entry ]
  %last.i.sroa.35.0 = phi <4 x i32> [ %last.i.sroa.35.2, %if.end.i.15 ], [ zeroinitializer, %entry ]
  %last.i.sroa.32.0 = phi <4 x i32> [ %last.i.sroa.32.2, %if.end.i.15 ], [ zeroinitializer, %entry ]
  %last.i.sroa.29.0 = phi <4 x i32> [ %last.i.sroa.29.2, %if.end.i.15 ], [ zeroinitializer, %entry ]
  %last.i.sroa.26.0 = phi <4 x i32> [ %last.i.sroa.26.2, %if.end.i.15 ], [ zeroinitializer, %entry ]
  %last.i.sroa.23.0 = phi <4 x i32> [ %last.i.sroa.23.2, %if.end.i.15 ], [ zeroinitializer, %entry ]
  %last.i.sroa.20.0 = phi <4 x i32> [ %last.i.sroa.20.2, %if.end.i.15 ], [ zeroinitializer, %entry ]
  %last.i.sroa.17.0 = phi <4 x i32> [ %last.i.sroa.17.2, %if.end.i.15 ], [ zeroinitializer, %entry ]
  %last.i.sroa.14.0 = phi <4 x i32> [ %last.i.sroa.14.2, %if.end.i.15 ], [ zeroinitializer, %entry ]
  %last.i.sroa.11.0 = phi <4 x i32> [ %last.i.sroa.11.2, %if.end.i.15 ], [ zeroinitializer, %entry ]
  %last.i.sroa.8.0 = phi <4 x i32> [ %last.i.sroa.8.2, %if.end.i.15 ], [ zeroinitializer, %entry ]
  %last.i.sroa.5.0 = phi <4 x i32> [ %last.i.sroa.5.2, %if.end.i.15 ], [ zeroinitializer, %entry ]
  %last.i.sroa.0.0 = phi <4 x i32> [ %last.i.sroa.0.2, %if.end.i.15 ], [ zeroinitializer, %entry ]
  %base.0.i6 = phi i32 [ %add28.i, %if.end.i.15 ], [ 0, %entry ]
  %add.i = or disjoint i32 %base.0.i6, %.pre
  %cmp18.i = icmp ult i32 %add.i, %per_cta
  br i1 %cmp18.i, label %if.then.i, label %if.end.i

for.cond34.i.preheader.loopexit:                  ; preds = %if.end.i.15
  %1 = xor <4 x i32> %last.i.sroa.5.2, %last.i.sroa.0.2
  %2 = xor <4 x i32> %last.i.sroa.8.2, %1
  %3 = xor <4 x i32> %last.i.sroa.11.2, %2
  %4 = xor <4 x i32> %last.i.sroa.14.2, %3
  %5 = xor <4 x i32> %last.i.sroa.17.2, %4
  %6 = xor <4 x i32> %last.i.sroa.20.2, %5
  %7 = xor <4 x i32> %last.i.sroa.23.2, %6
  %8 = xor <4 x i32> %last.i.sroa.26.2, %7
  %9 = xor <4 x i32> %last.i.sroa.29.2, %8
  %10 = xor <4 x i32> %last.i.sroa.32.2, %9
  %11 = xor <4 x i32> %last.i.sroa.35.2, %10
  %12 = xor <4 x i32> %last.i.sroa.38.2, %11
  %13 = xor <4 x i32> %last.i.sroa.41.2, %12
  %14 = xor <4 x i32> %last.i.sroa.44.2, %13
  %15 = xor <4 x i32> %last.i.sroa.47.2, %14
  br label %for.cond34.i.preheader

for.cond34.i.preheader:                           ; preds = %entry, %for.cond34.i.preheader.loopexit
  %xor.i.15 = phi <4 x i32> [ %15, %for.cond34.i.preheader.loopexit ], [ zeroinitializer, %entry ]
  %mul44.i = shl i32 %0, 7
  %add46.i = add i32 %mul44.i, %.pre
  %idxprom47.i = zext i32 %add46.i to i64
  %arrayidx48.i = getelementptr inbounds <4 x i32>, ptr addrspace(1) %output.coerce, i64 %idxprom47.i
  store <4 x i32> %xor.i.15, ptr addrspace(1) %arrayidx48.i, align 16, !tbaa !27
  ret void

if.then.i:                                        ; preds = %for.cond11.i.preheader
  %add19.i = add i32 %add.i, %mul.i
  %idxprom20.i = zext i32 %add19.i to i64
  %arrayidx21.i = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i
  %16 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i, align 16, !tbaa !27
  br label %if.end.i

if.end.i:                                         ; preds = %if.then.i, %for.cond11.i.preheader
  %last.i.sroa.0.2 = phi <4 x i32> [ %16, %if.then.i ], [ %last.i.sroa.0.0, %for.cond11.i.preheader ]
  %add17.i.1 = add nuw nsw i32 %add.i, 128
  %cmp18.i.1 = icmp ult i32 %add17.i.1, %per_cta
  br i1 %cmp18.i.1, label %if.then.i.1, label %if.end.i.1

if.then.i.1:                                      ; preds = %if.end.i
  %add19.i.1 = add i32 %add17.i.1, %mul.i
  %idxprom20.i.1 = zext i32 %add19.i.1 to i64
  %arrayidx21.i.1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.1
  %17 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.1, align 16, !tbaa !27
  br label %if.end.i.1

if.end.i.1:                                       ; preds = %if.then.i.1, %if.end.i
  %last.i.sroa.5.2 = phi <4 x i32> [ %17, %if.then.i.1 ], [ %last.i.sroa.5.0, %if.end.i ]
  %add17.i.2 = add nuw nsw i32 %add.i, 256
  %cmp18.i.2 = icmp ult i32 %add17.i.2, %per_cta
  br i1 %cmp18.i.2, label %if.then.i.2, label %if.end.i.2

if.then.i.2:                                      ; preds = %if.end.i.1
  %add19.i.2 = add i32 %add17.i.2, %mul.i
  %idxprom20.i.2 = zext i32 %add19.i.2 to i64
  %arrayidx21.i.2 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.2
  %18 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.2, align 16, !tbaa !27
  br label %if.end.i.2

if.end.i.2:                                       ; preds = %if.then.i.2, %if.end.i.1
  %last.i.sroa.8.2 = phi <4 x i32> [ %18, %if.then.i.2 ], [ %last.i.sroa.8.0, %if.end.i.1 ]
  %add17.i.3 = add nuw nsw i32 %add.i, 384
  %cmp18.i.3 = icmp ult i32 %add17.i.3, %per_cta
  br i1 %cmp18.i.3, label %if.then.i.3, label %if.end.i.3

if.then.i.3:                                      ; preds = %if.end.i.2
  %add19.i.3 = add i32 %add17.i.3, %mul.i
  %idxprom20.i.3 = zext i32 %add19.i.3 to i64
  %arrayidx21.i.3 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.3
  %19 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.3, align 16, !tbaa !27
  br label %if.end.i.3

if.end.i.3:                                       ; preds = %if.then.i.3, %if.end.i.2
  %last.i.sroa.11.2 = phi <4 x i32> [ %19, %if.then.i.3 ], [ %last.i.sroa.11.0, %if.end.i.2 ]
  %add17.i.4 = add nuw nsw i32 %add.i, 512
  %cmp18.i.4 = icmp ult i32 %add17.i.4, %per_cta
  br i1 %cmp18.i.4, label %if.then.i.4, label %if.end.i.4

if.then.i.4:                                      ; preds = %if.end.i.3
  %add19.i.4 = add i32 %add17.i.4, %mul.i
  %idxprom20.i.4 = zext i32 %add19.i.4 to i64
  %arrayidx21.i.4 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.4
  %20 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.4, align 16, !tbaa !27
  br label %if.end.i.4

if.end.i.4:                                       ; preds = %if.then.i.4, %if.end.i.3
  %last.i.sroa.14.2 = phi <4 x i32> [ %20, %if.then.i.4 ], [ %last.i.sroa.14.0, %if.end.i.3 ]
  %add17.i.5 = add nuw nsw i32 %add.i, 640
  %cmp18.i.5 = icmp ult i32 %add17.i.5, %per_cta
  br i1 %cmp18.i.5, label %if.then.i.5, label %if.end.i.5

if.then.i.5:                                      ; preds = %if.end.i.4
  %add19.i.5 = add i32 %add17.i.5, %mul.i
  %idxprom20.i.5 = zext i32 %add19.i.5 to i64
  %arrayidx21.i.5 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.5
  %21 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.5, align 16, !tbaa !27
  br label %if.end.i.5

if.end.i.5:                                       ; preds = %if.then.i.5, %if.end.i.4
  %last.i.sroa.17.2 = phi <4 x i32> [ %21, %if.then.i.5 ], [ %last.i.sroa.17.0, %if.end.i.4 ]
  %add17.i.6 = add nuw nsw i32 %add.i, 768
  %cmp18.i.6 = icmp ult i32 %add17.i.6, %per_cta
  br i1 %cmp18.i.6, label %if.then.i.6, label %if.end.i.6

if.then.i.6:                                      ; preds = %if.end.i.5
  %add19.i.6 = add i32 %add17.i.6, %mul.i
  %idxprom20.i.6 = zext i32 %add19.i.6 to i64
  %arrayidx21.i.6 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.6
  %22 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.6, align 16, !tbaa !27
  br label %if.end.i.6

if.end.i.6:                                       ; preds = %if.then.i.6, %if.end.i.5
  %last.i.sroa.20.2 = phi <4 x i32> [ %22, %if.then.i.6 ], [ %last.i.sroa.20.0, %if.end.i.5 ]
  %add17.i.7 = add nuw nsw i32 %add.i, 896
  %cmp18.i.7 = icmp ult i32 %add17.i.7, %per_cta
  br i1 %cmp18.i.7, label %if.then.i.7, label %if.end.i.7

if.then.i.7:                                      ; preds = %if.end.i.6
  %add19.i.7 = add i32 %add17.i.7, %mul.i
  %idxprom20.i.7 = zext i32 %add19.i.7 to i64
  %arrayidx21.i.7 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.7
  %23 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.7, align 16, !tbaa !27
  br label %if.end.i.7

if.end.i.7:                                       ; preds = %if.then.i.7, %if.end.i.6
  %last.i.sroa.23.2 = phi <4 x i32> [ %23, %if.then.i.7 ], [ %last.i.sroa.23.0, %if.end.i.6 ]
  %add17.i.8 = or disjoint i32 %add.i, 1024
  %cmp18.i.8 = icmp ult i32 %add17.i.8, %per_cta
  br i1 %cmp18.i.8, label %if.then.i.8, label %if.end.i.8

if.then.i.8:                                      ; preds = %if.end.i.7
  %add19.i.8 = add i32 %add17.i.8, %mul.i
  %idxprom20.i.8 = zext i32 %add19.i.8 to i64
  %arrayidx21.i.8 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.8
  %24 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.8, align 16, !tbaa !27
  br label %if.end.i.8

if.end.i.8:                                       ; preds = %if.then.i.8, %if.end.i.7
  %last.i.sroa.26.2 = phi <4 x i32> [ %24, %if.then.i.8 ], [ %last.i.sroa.26.0, %if.end.i.7 ]
  %add17.i.9 = add i32 %add.i, 1152
  %cmp18.i.9 = icmp ult i32 %add17.i.9, %per_cta
  br i1 %cmp18.i.9, label %if.then.i.9, label %if.end.i.9

if.then.i.9:                                      ; preds = %if.end.i.8
  %add19.i.9 = add i32 %add17.i.9, %mul.i
  %idxprom20.i.9 = zext i32 %add19.i.9 to i64
  %arrayidx21.i.9 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.9
  %25 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.9, align 16, !tbaa !27
  br label %if.end.i.9

if.end.i.9:                                       ; preds = %if.then.i.9, %if.end.i.8
  %last.i.sroa.29.2 = phi <4 x i32> [ %25, %if.then.i.9 ], [ %last.i.sroa.29.0, %if.end.i.8 ]
  %add17.i.10 = add i32 %add.i, 1280
  %cmp18.i.10 = icmp ult i32 %add17.i.10, %per_cta
  br i1 %cmp18.i.10, label %if.then.i.10, label %if.end.i.10

if.then.i.10:                                     ; preds = %if.end.i.9
  %add19.i.10 = add i32 %add17.i.10, %mul.i
  %idxprom20.i.10 = zext i32 %add19.i.10 to i64
  %arrayidx21.i.10 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.10
  %26 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.10, align 16, !tbaa !27
  br label %if.end.i.10

if.end.i.10:                                      ; preds = %if.then.i.10, %if.end.i.9
  %last.i.sroa.32.2 = phi <4 x i32> [ %26, %if.then.i.10 ], [ %last.i.sroa.32.0, %if.end.i.9 ]
  %add17.i.11 = add i32 %add.i, 1408
  %cmp18.i.11 = icmp ult i32 %add17.i.11, %per_cta
  br i1 %cmp18.i.11, label %if.then.i.11, label %if.end.i.11

if.then.i.11:                                     ; preds = %if.end.i.10
  %add19.i.11 = add i32 %add17.i.11, %mul.i
  %idxprom20.i.11 = zext i32 %add19.i.11 to i64
  %arrayidx21.i.11 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.11
  %27 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.11, align 16, !tbaa !27
  br label %if.end.i.11

if.end.i.11:                                      ; preds = %if.then.i.11, %if.end.i.10
  %last.i.sroa.35.2 = phi <4 x i32> [ %27, %if.then.i.11 ], [ %last.i.sroa.35.0, %if.end.i.10 ]
  %add17.i.12 = add i32 %add.i, 1536
  %cmp18.i.12 = icmp ult i32 %add17.i.12, %per_cta
  br i1 %cmp18.i.12, label %if.then.i.12, label %if.end.i.12

if.then.i.12:                                     ; preds = %if.end.i.11
  %add19.i.12 = add i32 %add17.i.12, %mul.i
  %idxprom20.i.12 = zext i32 %add19.i.12 to i64
  %arrayidx21.i.12 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.12
  %28 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.12, align 16, !tbaa !27
  br label %if.end.i.12

if.end.i.12:                                      ; preds = %if.then.i.12, %if.end.i.11
  %last.i.sroa.38.2 = phi <4 x i32> [ %28, %if.then.i.12 ], [ %last.i.sroa.38.0, %if.end.i.11 ]
  %add17.i.13 = add i32 %add.i, 1664
  %cmp18.i.13 = icmp ult i32 %add17.i.13, %per_cta
  br i1 %cmp18.i.13, label %if.then.i.13, label %if.end.i.13

if.then.i.13:                                     ; preds = %if.end.i.12
  %add19.i.13 = add i32 %add17.i.13, %mul.i
  %idxprom20.i.13 = zext i32 %add19.i.13 to i64
  %arrayidx21.i.13 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.13
  %29 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.13, align 16, !tbaa !27
  br label %if.end.i.13

if.end.i.13:                                      ; preds = %if.then.i.13, %if.end.i.12
  %last.i.sroa.41.2 = phi <4 x i32> [ %29, %if.then.i.13 ], [ %last.i.sroa.41.0, %if.end.i.12 ]
  %add17.i.14 = add i32 %add.i, 1792
  %cmp18.i.14 = icmp ult i32 %add17.i.14, %per_cta
  br i1 %cmp18.i.14, label %if.then.i.14, label %if.end.i.14

if.then.i.14:                                     ; preds = %if.end.i.13
  %add19.i.14 = add i32 %add17.i.14, %mul.i
  %idxprom20.i.14 = zext i32 %add19.i.14 to i64
  %arrayidx21.i.14 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.14
  %30 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.14, align 16, !tbaa !27
  br label %if.end.i.14

if.end.i.14:                                      ; preds = %if.then.i.14, %if.end.i.13
  %last.i.sroa.44.2 = phi <4 x i32> [ %30, %if.then.i.14 ], [ %last.i.sroa.44.0, %if.end.i.13 ]
  %add17.i.15 = add i32 %add.i, 1920
  %cmp18.i.15 = icmp ult i32 %add17.i.15, %per_cta
  br i1 %cmp18.i.15, label %if.then.i.15, label %if.end.i.15

if.then.i.15:                                     ; preds = %if.end.i.14
  %add19.i.15 = add i32 %add17.i.15, %mul.i
  %idxprom20.i.15 = zext i32 %add19.i.15 to i64
  %arrayidx21.i.15 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.15
  %31 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.15, align 16, !tbaa !27
  br label %if.end.i.15

if.end.i.15:                                      ; preds = %if.then.i.15, %if.end.i.14
  %last.i.sroa.47.2 = phi <4 x i32> [ %31, %if.then.i.15 ], [ %last.i.sroa.47.0, %if.end.i.14 ]
  %add28.i = add i32 %base.0.i6, 2048
  %cmp7.i = icmp ult i32 %add28.i, %per_cta
  br i1 %cmp7.i, label %for.cond11.i.preheader, label %for.cond34.i.preheader.loopexit, !llvm.loop !37
}

; Function Attrs: convergent mustprogress norecurse nounwind
define protected metaxgpu_kernel void @_Z12ceiling_readILi128ELi16EEvPVKDv4_jPS0_jjPj(ptr addrspace(1) noundef %input.coerce, ptr addrspace(1) nocapture noundef writeonly %output.coerce, i32 noundef %per_cta, i32 noundef %repeats, ptr addrspace(1) noundef %overlap.coerce) local_unnamed_addr #7 comdat {
entry:
  %cmp.not = icmp eq ptr addrspace(1) %overlap.coerce, null
  br i1 %cmp.not, label %if.end10, label %if.then

if.then:                                          ; preds = %entry
  %0 = tail call noundef range(i32 0, 1024) i32 @llvm.mxc.thread.id.x(), !range !26
  %cmp4 = icmp eq i32 %0, 0
  br i1 %cmp4, label %if.end.i27, label %if.end

if.end.i27:                                       ; preds = %if.then
  %1 = atomicrmw add ptr addrspace(1) %overlap.coerce, i32 1 syncscope("device-one-as") monotonic, align 4, !argrelate !31
  %add = add i32 %1, 1
  %add.ptr = getelementptr inbounds i8, ptr addrspace(1) %overlap.coerce, i64 4
  %2 = atomicrmw umax ptr addrspace(1) %add.ptr, i32 %add syncscope("device-one-as") monotonic, align 4, !argrelate !31
  %add.ptr8 = getelementptr inbounds i8, ptr addrspace(1) %overlap.coerce, i64 8
  %3 = atomicrmw add ptr addrspace(1) %add.ptr8, i32 1 syncscope("device-one-as") monotonic, align 4, !argrelate !31
  br label %if.end

if.end:                                           ; preds = %if.end.i27, %if.then
  fence syncscope("block") release
  tail call void @llvm.mxc.barrier()
  fence syncscope("block") acquire
  br label %if.end10

if.end10:                                         ; preds = %if.end, %entry
  %4 = tail call noundef range(i32 0, 2147483647) i32 @llvm.mxc.block.id.x(), !range !15
  %mul.i = mul i32 %4, %per_cta
  %cmp2.i50.not = icmp eq i32 %repeats, 0
  br i1 %cmp2.i50.not, label %for.cond34.i.preheader, label %for.cond6.i.preheader.lr.ph

for.cond6.i.preheader.lr.ph:                      ; preds = %if.end10
  %cmp7.i48.not = icmp eq i32 %per_cta, 0
  %5 = tail call range(i32 0, 1024) i32 @llvm.mxc.thread.id.x(), !range !26
  br i1 %cmp7.i48.not, label %for.cond34.i.preheader, label %for.cond6.i.preheader.us

for.cond6.i.preheader.us:                         ; preds = %for.cond6.i.preheader.lr.ph, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us
  %last.i.sroa.47.0 = phi <4 x i32> [ %last.i.sroa.47.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.44.0 = phi <4 x i32> [ %last.i.sroa.44.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.41.0 = phi <4 x i32> [ %last.i.sroa.41.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.38.0 = phi <4 x i32> [ %last.i.sroa.38.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.35.0 = phi <4 x i32> [ %last.i.sroa.35.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.32.0 = phi <4 x i32> [ %last.i.sroa.32.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.29.0 = phi <4 x i32> [ %last.i.sroa.29.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.26.0 = phi <4 x i32> [ %last.i.sroa.26.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.23.0 = phi <4 x i32> [ %last.i.sroa.23.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.20.0 = phi <4 x i32> [ %last.i.sroa.20.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.17.0 = phi <4 x i32> [ %last.i.sroa.17.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.14.0 = phi <4 x i32> [ %last.i.sroa.14.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.11.0 = phi <4 x i32> [ %last.i.sroa.11.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.8.0 = phi <4 x i32> [ %last.i.sroa.8.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.5.0 = phi <4 x i32> [ %last.i.sroa.5.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.0.0 = phi <4 x i32> [ %last.i.sroa.0.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %r.0.i51.us = phi i32 [ %inc31.i.us, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ 0, %for.cond6.i.preheader.lr.ph ]
  br label %for.cond11.i.preheader.us

if.then.i.us:                                     ; preds = %for.cond11.i.preheader.us
  %add19.i.us = add i32 %add.i.us, %mul.i
  %idxprom20.i.us = zext i32 %add19.i.us to i64
  %arrayidx21.i.us = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us
  %6 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us, align 16, !tbaa !27
  br label %if.end.i.us

if.end.i.us:                                      ; preds = %if.then.i.us, %for.cond11.i.preheader.us
  %last.i.sroa.0.1 = phi <4 x i32> [ %6, %if.then.i.us ], [ %last.i.sroa.0.2, %for.cond11.i.preheader.us ]
  %add17.i.us.1 = add nuw nsw i32 %add.i.us, 128
  %cmp18.i.us.1 = icmp ult i32 %add17.i.us.1, %per_cta
  br i1 %cmp18.i.us.1, label %if.then.i.us.1, label %if.end.i.us.1

if.then.i.us.1:                                   ; preds = %if.end.i.us
  %add19.i.us.1 = add i32 %add17.i.us.1, %mul.i
  %idxprom20.i.us.1 = zext i32 %add19.i.us.1 to i64
  %arrayidx21.i.us.1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.1
  %7 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.1, align 16, !tbaa !27
  br label %if.end.i.us.1

if.end.i.us.1:                                    ; preds = %if.then.i.us.1, %if.end.i.us
  %last.i.sroa.5.1 = phi <4 x i32> [ %7, %if.then.i.us.1 ], [ %last.i.sroa.5.2, %if.end.i.us ]
  %add17.i.us.2 = add nuw nsw i32 %add.i.us, 256
  %cmp18.i.us.2 = icmp ult i32 %add17.i.us.2, %per_cta
  br i1 %cmp18.i.us.2, label %if.then.i.us.2, label %if.end.i.us.2

if.then.i.us.2:                                   ; preds = %if.end.i.us.1
  %add19.i.us.2 = add i32 %add17.i.us.2, %mul.i
  %idxprom20.i.us.2 = zext i32 %add19.i.us.2 to i64
  %arrayidx21.i.us.2 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.2
  %8 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.2, align 16, !tbaa !27
  br label %if.end.i.us.2

if.end.i.us.2:                                    ; preds = %if.then.i.us.2, %if.end.i.us.1
  %last.i.sroa.8.1 = phi <4 x i32> [ %8, %if.then.i.us.2 ], [ %last.i.sroa.8.2, %if.end.i.us.1 ]
  %add17.i.us.3 = add nuw nsw i32 %add.i.us, 384
  %cmp18.i.us.3 = icmp ult i32 %add17.i.us.3, %per_cta
  br i1 %cmp18.i.us.3, label %if.then.i.us.3, label %if.end.i.us.3

if.then.i.us.3:                                   ; preds = %if.end.i.us.2
  %add19.i.us.3 = add i32 %add17.i.us.3, %mul.i
  %idxprom20.i.us.3 = zext i32 %add19.i.us.3 to i64
  %arrayidx21.i.us.3 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.3
  %9 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.3, align 16, !tbaa !27
  br label %if.end.i.us.3

if.end.i.us.3:                                    ; preds = %if.then.i.us.3, %if.end.i.us.2
  %last.i.sroa.11.1 = phi <4 x i32> [ %9, %if.then.i.us.3 ], [ %last.i.sroa.11.2, %if.end.i.us.2 ]
  %add17.i.us.4 = add nuw nsw i32 %add.i.us, 512
  %cmp18.i.us.4 = icmp ult i32 %add17.i.us.4, %per_cta
  br i1 %cmp18.i.us.4, label %if.then.i.us.4, label %if.end.i.us.4

if.then.i.us.4:                                   ; preds = %if.end.i.us.3
  %add19.i.us.4 = add i32 %add17.i.us.4, %mul.i
  %idxprom20.i.us.4 = zext i32 %add19.i.us.4 to i64
  %arrayidx21.i.us.4 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.4
  %10 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.4, align 16, !tbaa !27
  br label %if.end.i.us.4

if.end.i.us.4:                                    ; preds = %if.then.i.us.4, %if.end.i.us.3
  %last.i.sroa.14.1 = phi <4 x i32> [ %10, %if.then.i.us.4 ], [ %last.i.sroa.14.2, %if.end.i.us.3 ]
  %add17.i.us.5 = add nuw nsw i32 %add.i.us, 640
  %cmp18.i.us.5 = icmp ult i32 %add17.i.us.5, %per_cta
  br i1 %cmp18.i.us.5, label %if.then.i.us.5, label %if.end.i.us.5

if.then.i.us.5:                                   ; preds = %if.end.i.us.4
  %add19.i.us.5 = add i32 %add17.i.us.5, %mul.i
  %idxprom20.i.us.5 = zext i32 %add19.i.us.5 to i64
  %arrayidx21.i.us.5 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.5
  %11 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.5, align 16, !tbaa !27
  br label %if.end.i.us.5

if.end.i.us.5:                                    ; preds = %if.then.i.us.5, %if.end.i.us.4
  %last.i.sroa.17.1 = phi <4 x i32> [ %11, %if.then.i.us.5 ], [ %last.i.sroa.17.2, %if.end.i.us.4 ]
  %add17.i.us.6 = add nuw nsw i32 %add.i.us, 768
  %cmp18.i.us.6 = icmp ult i32 %add17.i.us.6, %per_cta
  br i1 %cmp18.i.us.6, label %if.then.i.us.6, label %if.end.i.us.6

if.then.i.us.6:                                   ; preds = %if.end.i.us.5
  %add19.i.us.6 = add i32 %add17.i.us.6, %mul.i
  %idxprom20.i.us.6 = zext i32 %add19.i.us.6 to i64
  %arrayidx21.i.us.6 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.6
  %12 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.6, align 16, !tbaa !27
  br label %if.end.i.us.6

if.end.i.us.6:                                    ; preds = %if.then.i.us.6, %if.end.i.us.5
  %last.i.sroa.20.1 = phi <4 x i32> [ %12, %if.then.i.us.6 ], [ %last.i.sroa.20.2, %if.end.i.us.5 ]
  %add17.i.us.7 = add nuw nsw i32 %add.i.us, 896
  %cmp18.i.us.7 = icmp ult i32 %add17.i.us.7, %per_cta
  br i1 %cmp18.i.us.7, label %if.then.i.us.7, label %if.end.i.us.7

if.then.i.us.7:                                   ; preds = %if.end.i.us.6
  %add19.i.us.7 = add i32 %add17.i.us.7, %mul.i
  %idxprom20.i.us.7 = zext i32 %add19.i.us.7 to i64
  %arrayidx21.i.us.7 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.7
  %13 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.7, align 16, !tbaa !27
  br label %if.end.i.us.7

if.end.i.us.7:                                    ; preds = %if.then.i.us.7, %if.end.i.us.6
  %last.i.sroa.23.1 = phi <4 x i32> [ %13, %if.then.i.us.7 ], [ %last.i.sroa.23.2, %if.end.i.us.6 ]
  %add17.i.us.8 = or disjoint i32 %add.i.us, 1024
  %cmp18.i.us.8 = icmp ult i32 %add17.i.us.8, %per_cta
  br i1 %cmp18.i.us.8, label %if.then.i.us.8, label %if.end.i.us.8

if.then.i.us.8:                                   ; preds = %if.end.i.us.7
  %add19.i.us.8 = add i32 %add17.i.us.8, %mul.i
  %idxprom20.i.us.8 = zext i32 %add19.i.us.8 to i64
  %arrayidx21.i.us.8 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.8
  %14 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.8, align 16, !tbaa !27
  br label %if.end.i.us.8

if.end.i.us.8:                                    ; preds = %if.then.i.us.8, %if.end.i.us.7
  %last.i.sroa.26.1 = phi <4 x i32> [ %14, %if.then.i.us.8 ], [ %last.i.sroa.26.2, %if.end.i.us.7 ]
  %add17.i.us.9 = add i32 %add.i.us, 1152
  %cmp18.i.us.9 = icmp ult i32 %add17.i.us.9, %per_cta
  br i1 %cmp18.i.us.9, label %if.then.i.us.9, label %if.end.i.us.9

if.then.i.us.9:                                   ; preds = %if.end.i.us.8
  %add19.i.us.9 = add i32 %add17.i.us.9, %mul.i
  %idxprom20.i.us.9 = zext i32 %add19.i.us.9 to i64
  %arrayidx21.i.us.9 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.9
  %15 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.9, align 16, !tbaa !27
  br label %if.end.i.us.9

if.end.i.us.9:                                    ; preds = %if.then.i.us.9, %if.end.i.us.8
  %last.i.sroa.29.1 = phi <4 x i32> [ %15, %if.then.i.us.9 ], [ %last.i.sroa.29.2, %if.end.i.us.8 ]
  %add17.i.us.10 = add i32 %add.i.us, 1280
  %cmp18.i.us.10 = icmp ult i32 %add17.i.us.10, %per_cta
  br i1 %cmp18.i.us.10, label %if.then.i.us.10, label %if.end.i.us.10

if.then.i.us.10:                                  ; preds = %if.end.i.us.9
  %add19.i.us.10 = add i32 %add17.i.us.10, %mul.i
  %idxprom20.i.us.10 = zext i32 %add19.i.us.10 to i64
  %arrayidx21.i.us.10 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.10
  %16 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.10, align 16, !tbaa !27
  br label %if.end.i.us.10

if.end.i.us.10:                                   ; preds = %if.then.i.us.10, %if.end.i.us.9
  %last.i.sroa.32.1 = phi <4 x i32> [ %16, %if.then.i.us.10 ], [ %last.i.sroa.32.2, %if.end.i.us.9 ]
  %add17.i.us.11 = add i32 %add.i.us, 1408
  %cmp18.i.us.11 = icmp ult i32 %add17.i.us.11, %per_cta
  br i1 %cmp18.i.us.11, label %if.then.i.us.11, label %if.end.i.us.11

if.then.i.us.11:                                  ; preds = %if.end.i.us.10
  %add19.i.us.11 = add i32 %add17.i.us.11, %mul.i
  %idxprom20.i.us.11 = zext i32 %add19.i.us.11 to i64
  %arrayidx21.i.us.11 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.11
  %17 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.11, align 16, !tbaa !27
  br label %if.end.i.us.11

if.end.i.us.11:                                   ; preds = %if.then.i.us.11, %if.end.i.us.10
  %last.i.sroa.35.1 = phi <4 x i32> [ %17, %if.then.i.us.11 ], [ %last.i.sroa.35.2, %if.end.i.us.10 ]
  %add17.i.us.12 = add i32 %add.i.us, 1536
  %cmp18.i.us.12 = icmp ult i32 %add17.i.us.12, %per_cta
  br i1 %cmp18.i.us.12, label %if.then.i.us.12, label %if.end.i.us.12

if.then.i.us.12:                                  ; preds = %if.end.i.us.11
  %add19.i.us.12 = add i32 %add17.i.us.12, %mul.i
  %idxprom20.i.us.12 = zext i32 %add19.i.us.12 to i64
  %arrayidx21.i.us.12 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.12
  %18 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.12, align 16, !tbaa !27
  br label %if.end.i.us.12

if.end.i.us.12:                                   ; preds = %if.then.i.us.12, %if.end.i.us.11
  %last.i.sroa.38.1 = phi <4 x i32> [ %18, %if.then.i.us.12 ], [ %last.i.sroa.38.2, %if.end.i.us.11 ]
  %add17.i.us.13 = add i32 %add.i.us, 1664
  %cmp18.i.us.13 = icmp ult i32 %add17.i.us.13, %per_cta
  br i1 %cmp18.i.us.13, label %if.then.i.us.13, label %if.end.i.us.13

if.then.i.us.13:                                  ; preds = %if.end.i.us.12
  %add19.i.us.13 = add i32 %add17.i.us.13, %mul.i
  %idxprom20.i.us.13 = zext i32 %add19.i.us.13 to i64
  %arrayidx21.i.us.13 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.13
  %19 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.13, align 16, !tbaa !27
  br label %if.end.i.us.13

if.end.i.us.13:                                   ; preds = %if.then.i.us.13, %if.end.i.us.12
  %last.i.sroa.41.1 = phi <4 x i32> [ %19, %if.then.i.us.13 ], [ %last.i.sroa.41.2, %if.end.i.us.12 ]
  %add17.i.us.14 = add i32 %add.i.us, 1792
  %cmp18.i.us.14 = icmp ult i32 %add17.i.us.14, %per_cta
  br i1 %cmp18.i.us.14, label %if.then.i.us.14, label %if.end.i.us.14

if.then.i.us.14:                                  ; preds = %if.end.i.us.13
  %add19.i.us.14 = add i32 %add17.i.us.14, %mul.i
  %idxprom20.i.us.14 = zext i32 %add19.i.us.14 to i64
  %arrayidx21.i.us.14 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.14
  %20 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.14, align 16, !tbaa !27
  br label %if.end.i.us.14

if.end.i.us.14:                                   ; preds = %if.then.i.us.14, %if.end.i.us.13
  %last.i.sroa.44.1 = phi <4 x i32> [ %20, %if.then.i.us.14 ], [ %last.i.sroa.44.2, %if.end.i.us.13 ]
  %add17.i.us.15 = add i32 %add.i.us, 1920
  %cmp18.i.us.15 = icmp ult i32 %add17.i.us.15, %per_cta
  br i1 %cmp18.i.us.15, label %if.then.i.us.15, label %if.end.i.us.15

if.then.i.us.15:                                  ; preds = %if.end.i.us.14
  %add19.i.us.15 = add i32 %add17.i.us.15, %mul.i
  %idxprom20.i.us.15 = zext i32 %add19.i.us.15 to i64
  %arrayidx21.i.us.15 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.15
  %21 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.15, align 16, !tbaa !27
  br label %if.end.i.us.15

if.end.i.us.15:                                   ; preds = %if.then.i.us.15, %if.end.i.us.14
  %last.i.sroa.47.1 = phi <4 x i32> [ %21, %if.then.i.us.15 ], [ %last.i.sroa.47.2, %if.end.i.us.14 ]
  %add28.i.us = add i32 %base.0.i49.us, 2048
  %cmp7.i.us = icmp ult i32 %add28.i.us, %per_cta
  br i1 %cmp7.i.us, label %for.cond11.i.preheader.us, label %for.cond6.i.for.cond.cleanup8.i_crit_edge.us, !llvm.loop !37

for.cond11.i.preheader.us:                        ; preds = %for.cond6.i.preheader.us, %if.end.i.us.15
  %last.i.sroa.47.2 = phi <4 x i32> [ %last.i.sroa.47.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.47.1, %if.end.i.us.15 ]
  %last.i.sroa.44.2 = phi <4 x i32> [ %last.i.sroa.44.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.44.1, %if.end.i.us.15 ]
  %last.i.sroa.41.2 = phi <4 x i32> [ %last.i.sroa.41.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.41.1, %if.end.i.us.15 ]
  %last.i.sroa.38.2 = phi <4 x i32> [ %last.i.sroa.38.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.38.1, %if.end.i.us.15 ]
  %last.i.sroa.35.2 = phi <4 x i32> [ %last.i.sroa.35.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.35.1, %if.end.i.us.15 ]
  %last.i.sroa.32.2 = phi <4 x i32> [ %last.i.sroa.32.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.32.1, %if.end.i.us.15 ]
  %last.i.sroa.29.2 = phi <4 x i32> [ %last.i.sroa.29.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.29.1, %if.end.i.us.15 ]
  %last.i.sroa.26.2 = phi <4 x i32> [ %last.i.sroa.26.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.26.1, %if.end.i.us.15 ]
  %last.i.sroa.23.2 = phi <4 x i32> [ %last.i.sroa.23.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.23.1, %if.end.i.us.15 ]
  %last.i.sroa.20.2 = phi <4 x i32> [ %last.i.sroa.20.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.20.1, %if.end.i.us.15 ]
  %last.i.sroa.17.2 = phi <4 x i32> [ %last.i.sroa.17.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.17.1, %if.end.i.us.15 ]
  %last.i.sroa.14.2 = phi <4 x i32> [ %last.i.sroa.14.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.14.1, %if.end.i.us.15 ]
  %last.i.sroa.11.2 = phi <4 x i32> [ %last.i.sroa.11.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.11.1, %if.end.i.us.15 ]
  %last.i.sroa.8.2 = phi <4 x i32> [ %last.i.sroa.8.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.8.1, %if.end.i.us.15 ]
  %last.i.sroa.5.2 = phi <4 x i32> [ %last.i.sroa.5.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.5.1, %if.end.i.us.15 ]
  %last.i.sroa.0.2 = phi <4 x i32> [ %last.i.sroa.0.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.0.1, %if.end.i.us.15 ]
  %base.0.i49.us = phi i32 [ 0, %for.cond6.i.preheader.us ], [ %add28.i.us, %if.end.i.us.15 ]
  %add.i.us = or disjoint i32 %base.0.i49.us, %5
  %cmp18.i.us = icmp ult i32 %add.i.us, %per_cta
  br i1 %cmp18.i.us, label %if.then.i.us, label %if.end.i.us

for.cond6.i.for.cond.cleanup8.i_crit_edge.us:     ; preds = %if.end.i.us.15
  %inc31.i.us = add nuw i32 %r.0.i51.us, 1
  %exitcond.not = icmp eq i32 %inc31.i.us, %repeats
  br i1 %exitcond.not, label %for.cond34.i.preheader, label %for.cond6.i.preheader.us, !llvm.loop !38

for.cond34.i.preheader:                           ; preds = %for.cond6.i.for.cond.cleanup8.i_crit_edge.us, %for.cond6.i.preheader.lr.ph, %if.end10
  %last.i.sroa.47.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.47.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.44.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.44.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.41.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.41.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.38.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.38.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.35.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.35.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.32.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.32.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.29.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.29.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.26.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.26.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.23.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.23.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.20.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.20.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.17.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.17.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.14.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.14.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.11.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.11.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.8.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.8.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.5.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.5.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.0.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.0.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %xor.i.1 = xor <4 x i32> %last.i.sroa.5.3, %last.i.sroa.0.3
  %xor.i.2 = xor <4 x i32> %last.i.sroa.8.3, %xor.i.1
  %xor.i.3 = xor <4 x i32> %last.i.sroa.11.3, %xor.i.2
  %xor.i.4 = xor <4 x i32> %last.i.sroa.14.3, %xor.i.3
  %xor.i.5 = xor <4 x i32> %last.i.sroa.17.3, %xor.i.4
  %xor.i.6 = xor <4 x i32> %last.i.sroa.20.3, %xor.i.5
  %xor.i.7 = xor <4 x i32> %last.i.sroa.23.3, %xor.i.6
  %xor.i.8 = xor <4 x i32> %last.i.sroa.26.3, %xor.i.7
  %xor.i.9 = xor <4 x i32> %last.i.sroa.29.3, %xor.i.8
  %xor.i.10 = xor <4 x i32> %last.i.sroa.32.3, %xor.i.9
  %xor.i.11 = xor <4 x i32> %last.i.sroa.35.3, %xor.i.10
  %xor.i.12 = xor <4 x i32> %last.i.sroa.38.3, %xor.i.11
  %xor.i.13 = xor <4 x i32> %last.i.sroa.41.3, %xor.i.12
  %xor.i.14 = xor <4 x i32> %last.i.sroa.44.3, %xor.i.13
  %xor.i.15 = xor <4 x i32> %last.i.sroa.47.3, %xor.i.14
  %mul44.i = shl i32 %4, 7
  %22 = tail call noundef range(i32 0, 1024) i32 @llvm.mxc.thread.id.x(), !range !26
  %add46.i = add i32 %mul44.i, %22
  %idxprom47.i = zext i32 %add46.i to i64
  %arrayidx48.i = getelementptr inbounds <4 x i32>, ptr addrspace(1) %output.coerce, i64 %idxprom47.i
  store <4 x i32> %xor.i.15, ptr addrspace(1) %arrayidx48.i, align 16, !tbaa !27
  br i1 %cmp.not, label %if.end20, label %if.then12

if.then12:                                        ; preds = %for.cond34.i.preheader
  fence syncscope("block") release
  tail call void @llvm.mxc.barrier()
  fence syncscope("block") acquire
  %cmp14 = icmp eq i32 %22, 0
  br i1 %cmp14, label %if.then15, label %if.end20

if.then15:                                        ; preds = %if.then12
  %add.ptr16 = getelementptr inbounds i8, ptr addrspace(1) %overlap.coerce, i64 12
  %23 = atomicrmw add ptr addrspace(1) %add.ptr16, i32 1 syncscope("device-one-as") monotonic, align 4, !argrelate !31
  %24 = atomicrmw sub ptr addrspace(1) %overlap.coerce, i32 1 syncscope("device-one-as") monotonic, align 4, !argrelate !31
  br label %if.end20

if.end20:                                         ; preds = %if.then12, %if.then15, %for.cond34.i.preheader
  ret void
}

; Function Attrs: mustprogress nofree norecurse nounwind memory(argmem: readwrite, inaccessiblemem: readwrite)
define protected metaxgpu_kernel void @_Z12prewarm_readILi128ELi32EEvPVKDv4_jPS0_j(ptr addrspace(1) noundef %input.coerce, ptr addrspace(1) nocapture noundef writeonly %output.coerce, i32 noundef %per_cta) local_unnamed_addr #6 comdat {
entry:
  %0 = tail call noundef range(i32 0, 2147483647) i32 @llvm.mxc.block.id.x(), !range !15
  %mul.i = mul i32 %0, %per_cta
  %cmp7.i5.not = icmp eq i32 %per_cta, 0
  %.pre = tail call noundef range(i32 0, 1024) i32 @llvm.mxc.thread.id.x(), !range !26
  br i1 %cmp7.i5.not, label %for.cond34.i.preheader, label %for.cond11.i.preheader

for.cond11.i.preheader:                           ; preds = %entry, %if.end.i.31
  %last.i.sroa.95.0 = phi <4 x i32> [ %last.i.sroa.95.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.92.0 = phi <4 x i32> [ %last.i.sroa.92.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.89.0 = phi <4 x i32> [ %last.i.sroa.89.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.86.0 = phi <4 x i32> [ %last.i.sroa.86.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.83.0 = phi <4 x i32> [ %last.i.sroa.83.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.80.0 = phi <4 x i32> [ %last.i.sroa.80.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.77.0 = phi <4 x i32> [ %last.i.sroa.77.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.74.0 = phi <4 x i32> [ %last.i.sroa.74.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.71.0 = phi <4 x i32> [ %last.i.sroa.71.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.68.0 = phi <4 x i32> [ %last.i.sroa.68.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.65.0 = phi <4 x i32> [ %last.i.sroa.65.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.62.0 = phi <4 x i32> [ %last.i.sroa.62.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.59.0 = phi <4 x i32> [ %last.i.sroa.59.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.56.0 = phi <4 x i32> [ %last.i.sroa.56.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.53.0 = phi <4 x i32> [ %last.i.sroa.53.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.50.0 = phi <4 x i32> [ %last.i.sroa.50.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.47.0 = phi <4 x i32> [ %last.i.sroa.47.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.44.0 = phi <4 x i32> [ %last.i.sroa.44.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.41.0 = phi <4 x i32> [ %last.i.sroa.41.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.38.0 = phi <4 x i32> [ %last.i.sroa.38.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.35.0 = phi <4 x i32> [ %last.i.sroa.35.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.32.0 = phi <4 x i32> [ %last.i.sroa.32.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.29.0 = phi <4 x i32> [ %last.i.sroa.29.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.26.0 = phi <4 x i32> [ %last.i.sroa.26.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.23.0 = phi <4 x i32> [ %last.i.sroa.23.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.20.0 = phi <4 x i32> [ %last.i.sroa.20.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.17.0 = phi <4 x i32> [ %last.i.sroa.17.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.14.0 = phi <4 x i32> [ %last.i.sroa.14.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.11.0 = phi <4 x i32> [ %last.i.sroa.11.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.8.0 = phi <4 x i32> [ %last.i.sroa.8.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.5.0 = phi <4 x i32> [ %last.i.sroa.5.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.0.0 = phi <4 x i32> [ %last.i.sroa.0.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %base.0.i6 = phi i32 [ %add28.i, %if.end.i.31 ], [ 0, %entry ]
  %add.i = or disjoint i32 %base.0.i6, %.pre
  %cmp18.i = icmp ult i32 %add.i, %per_cta
  br i1 %cmp18.i, label %if.then.i, label %if.end.i

for.cond34.i.preheader.loopexit:                  ; preds = %if.end.i.31
  %1 = xor <4 x i32> %last.i.sroa.5.2, %last.i.sroa.0.2
  %2 = xor <4 x i32> %last.i.sroa.8.2, %1
  %3 = xor <4 x i32> %last.i.sroa.11.2, %2
  %4 = xor <4 x i32> %last.i.sroa.14.2, %3
  %5 = xor <4 x i32> %last.i.sroa.17.2, %4
  %6 = xor <4 x i32> %last.i.sroa.20.2, %5
  %7 = xor <4 x i32> %last.i.sroa.23.2, %6
  %8 = xor <4 x i32> %last.i.sroa.26.2, %7
  %9 = xor <4 x i32> %last.i.sroa.29.2, %8
  %10 = xor <4 x i32> %last.i.sroa.32.2, %9
  %11 = xor <4 x i32> %last.i.sroa.35.2, %10
  %12 = xor <4 x i32> %last.i.sroa.38.2, %11
  %13 = xor <4 x i32> %last.i.sroa.41.2, %12
  %14 = xor <4 x i32> %last.i.sroa.44.2, %13
  %15 = xor <4 x i32> %last.i.sroa.47.2, %14
  %16 = xor <4 x i32> %last.i.sroa.50.2, %15
  %17 = xor <4 x i32> %last.i.sroa.53.2, %16
  %18 = xor <4 x i32> %last.i.sroa.56.2, %17
  %19 = xor <4 x i32> %last.i.sroa.59.2, %18
  %20 = xor <4 x i32> %last.i.sroa.62.2, %19
  %21 = xor <4 x i32> %last.i.sroa.65.2, %20
  %22 = xor <4 x i32> %last.i.sroa.68.2, %21
  %23 = xor <4 x i32> %last.i.sroa.71.2, %22
  %24 = xor <4 x i32> %last.i.sroa.74.2, %23
  %25 = xor <4 x i32> %last.i.sroa.77.2, %24
  %26 = xor <4 x i32> %last.i.sroa.80.2, %25
  %27 = xor <4 x i32> %last.i.sroa.83.2, %26
  %28 = xor <4 x i32> %last.i.sroa.86.2, %27
  %29 = xor <4 x i32> %last.i.sroa.89.2, %28
  %30 = xor <4 x i32> %last.i.sroa.92.2, %29
  %31 = xor <4 x i32> %last.i.sroa.95.2, %30
  br label %for.cond34.i.preheader

for.cond34.i.preheader:                           ; preds = %entry, %for.cond34.i.preheader.loopexit
  %xor.i.31 = phi <4 x i32> [ %31, %for.cond34.i.preheader.loopexit ], [ zeroinitializer, %entry ]
  %mul44.i = shl i32 %0, 7
  %add46.i = add i32 %mul44.i, %.pre
  %idxprom47.i = zext i32 %add46.i to i64
  %arrayidx48.i = getelementptr inbounds <4 x i32>, ptr addrspace(1) %output.coerce, i64 %idxprom47.i
  store <4 x i32> %xor.i.31, ptr addrspace(1) %arrayidx48.i, align 16, !tbaa !27
  ret void

if.then.i:                                        ; preds = %for.cond11.i.preheader
  %add19.i = add i32 %add.i, %mul.i
  %idxprom20.i = zext i32 %add19.i to i64
  %arrayidx21.i = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i
  %32 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i, align 16, !tbaa !27
  br label %if.end.i

if.end.i:                                         ; preds = %if.then.i, %for.cond11.i.preheader
  %last.i.sroa.0.2 = phi <4 x i32> [ %32, %if.then.i ], [ %last.i.sroa.0.0, %for.cond11.i.preheader ]
  %add17.i.1 = add nuw nsw i32 %add.i, 128
  %cmp18.i.1 = icmp ult i32 %add17.i.1, %per_cta
  br i1 %cmp18.i.1, label %if.then.i.1, label %if.end.i.1

if.then.i.1:                                      ; preds = %if.end.i
  %add19.i.1 = add i32 %add17.i.1, %mul.i
  %idxprom20.i.1 = zext i32 %add19.i.1 to i64
  %arrayidx21.i.1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.1
  %33 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.1, align 16, !tbaa !27
  br label %if.end.i.1

if.end.i.1:                                       ; preds = %if.then.i.1, %if.end.i
  %last.i.sroa.5.2 = phi <4 x i32> [ %33, %if.then.i.1 ], [ %last.i.sroa.5.0, %if.end.i ]
  %add17.i.2 = add nuw nsw i32 %add.i, 256
  %cmp18.i.2 = icmp ult i32 %add17.i.2, %per_cta
  br i1 %cmp18.i.2, label %if.then.i.2, label %if.end.i.2

if.then.i.2:                                      ; preds = %if.end.i.1
  %add19.i.2 = add i32 %add17.i.2, %mul.i
  %idxprom20.i.2 = zext i32 %add19.i.2 to i64
  %arrayidx21.i.2 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.2
  %34 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.2, align 16, !tbaa !27
  br label %if.end.i.2

if.end.i.2:                                       ; preds = %if.then.i.2, %if.end.i.1
  %last.i.sroa.8.2 = phi <4 x i32> [ %34, %if.then.i.2 ], [ %last.i.sroa.8.0, %if.end.i.1 ]
  %add17.i.3 = add nuw nsw i32 %add.i, 384
  %cmp18.i.3 = icmp ult i32 %add17.i.3, %per_cta
  br i1 %cmp18.i.3, label %if.then.i.3, label %if.end.i.3

if.then.i.3:                                      ; preds = %if.end.i.2
  %add19.i.3 = add i32 %add17.i.3, %mul.i
  %idxprom20.i.3 = zext i32 %add19.i.3 to i64
  %arrayidx21.i.3 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.3
  %35 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.3, align 16, !tbaa !27
  br label %if.end.i.3

if.end.i.3:                                       ; preds = %if.then.i.3, %if.end.i.2
  %last.i.sroa.11.2 = phi <4 x i32> [ %35, %if.then.i.3 ], [ %last.i.sroa.11.0, %if.end.i.2 ]
  %add17.i.4 = add nuw nsw i32 %add.i, 512
  %cmp18.i.4 = icmp ult i32 %add17.i.4, %per_cta
  br i1 %cmp18.i.4, label %if.then.i.4, label %if.end.i.4

if.then.i.4:                                      ; preds = %if.end.i.3
  %add19.i.4 = add i32 %add17.i.4, %mul.i
  %idxprom20.i.4 = zext i32 %add19.i.4 to i64
  %arrayidx21.i.4 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.4
  %36 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.4, align 16, !tbaa !27
  br label %if.end.i.4

if.end.i.4:                                       ; preds = %if.then.i.4, %if.end.i.3
  %last.i.sroa.14.2 = phi <4 x i32> [ %36, %if.then.i.4 ], [ %last.i.sroa.14.0, %if.end.i.3 ]
  %add17.i.5 = add nuw nsw i32 %add.i, 640
  %cmp18.i.5 = icmp ult i32 %add17.i.5, %per_cta
  br i1 %cmp18.i.5, label %if.then.i.5, label %if.end.i.5

if.then.i.5:                                      ; preds = %if.end.i.4
  %add19.i.5 = add i32 %add17.i.5, %mul.i
  %idxprom20.i.5 = zext i32 %add19.i.5 to i64
  %arrayidx21.i.5 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.5
  %37 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.5, align 16, !tbaa !27
  br label %if.end.i.5

if.end.i.5:                                       ; preds = %if.then.i.5, %if.end.i.4
  %last.i.sroa.17.2 = phi <4 x i32> [ %37, %if.then.i.5 ], [ %last.i.sroa.17.0, %if.end.i.4 ]
  %add17.i.6 = add nuw nsw i32 %add.i, 768
  %cmp18.i.6 = icmp ult i32 %add17.i.6, %per_cta
  br i1 %cmp18.i.6, label %if.then.i.6, label %if.end.i.6

if.then.i.6:                                      ; preds = %if.end.i.5
  %add19.i.6 = add i32 %add17.i.6, %mul.i
  %idxprom20.i.6 = zext i32 %add19.i.6 to i64
  %arrayidx21.i.6 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.6
  %38 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.6, align 16, !tbaa !27
  br label %if.end.i.6

if.end.i.6:                                       ; preds = %if.then.i.6, %if.end.i.5
  %last.i.sroa.20.2 = phi <4 x i32> [ %38, %if.then.i.6 ], [ %last.i.sroa.20.0, %if.end.i.5 ]
  %add17.i.7 = add nuw nsw i32 %add.i, 896
  %cmp18.i.7 = icmp ult i32 %add17.i.7, %per_cta
  br i1 %cmp18.i.7, label %if.then.i.7, label %if.end.i.7

if.then.i.7:                                      ; preds = %if.end.i.6
  %add19.i.7 = add i32 %add17.i.7, %mul.i
  %idxprom20.i.7 = zext i32 %add19.i.7 to i64
  %arrayidx21.i.7 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.7
  %39 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.7, align 16, !tbaa !27
  br label %if.end.i.7

if.end.i.7:                                       ; preds = %if.then.i.7, %if.end.i.6
  %last.i.sroa.23.2 = phi <4 x i32> [ %39, %if.then.i.7 ], [ %last.i.sroa.23.0, %if.end.i.6 ]
  %add17.i.8 = or disjoint i32 %add.i, 1024
  %cmp18.i.8 = icmp ult i32 %add17.i.8, %per_cta
  br i1 %cmp18.i.8, label %if.then.i.8, label %if.end.i.8

if.then.i.8:                                      ; preds = %if.end.i.7
  %add19.i.8 = add i32 %add17.i.8, %mul.i
  %idxprom20.i.8 = zext i32 %add19.i.8 to i64
  %arrayidx21.i.8 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.8
  %40 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.8, align 16, !tbaa !27
  br label %if.end.i.8

if.end.i.8:                                       ; preds = %if.then.i.8, %if.end.i.7
  %last.i.sroa.26.2 = phi <4 x i32> [ %40, %if.then.i.8 ], [ %last.i.sroa.26.0, %if.end.i.7 ]
  %add17.i.9 = add nuw nsw i32 %add.i, 1152
  %cmp18.i.9 = icmp ult i32 %add17.i.9, %per_cta
  br i1 %cmp18.i.9, label %if.then.i.9, label %if.end.i.9

if.then.i.9:                                      ; preds = %if.end.i.8
  %add19.i.9 = add i32 %add17.i.9, %mul.i
  %idxprom20.i.9 = zext i32 %add19.i.9 to i64
  %arrayidx21.i.9 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.9
  %41 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.9, align 16, !tbaa !27
  br label %if.end.i.9

if.end.i.9:                                       ; preds = %if.then.i.9, %if.end.i.8
  %last.i.sroa.29.2 = phi <4 x i32> [ %41, %if.then.i.9 ], [ %last.i.sroa.29.0, %if.end.i.8 ]
  %add17.i.10 = add nuw nsw i32 %add.i, 1280
  %cmp18.i.10 = icmp ult i32 %add17.i.10, %per_cta
  br i1 %cmp18.i.10, label %if.then.i.10, label %if.end.i.10

if.then.i.10:                                     ; preds = %if.end.i.9
  %add19.i.10 = add i32 %add17.i.10, %mul.i
  %idxprom20.i.10 = zext i32 %add19.i.10 to i64
  %arrayidx21.i.10 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.10
  %42 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.10, align 16, !tbaa !27
  br label %if.end.i.10

if.end.i.10:                                      ; preds = %if.then.i.10, %if.end.i.9
  %last.i.sroa.32.2 = phi <4 x i32> [ %42, %if.then.i.10 ], [ %last.i.sroa.32.0, %if.end.i.9 ]
  %add17.i.11 = add nuw nsw i32 %add.i, 1408
  %cmp18.i.11 = icmp ult i32 %add17.i.11, %per_cta
  br i1 %cmp18.i.11, label %if.then.i.11, label %if.end.i.11

if.then.i.11:                                     ; preds = %if.end.i.10
  %add19.i.11 = add i32 %add17.i.11, %mul.i
  %idxprom20.i.11 = zext i32 %add19.i.11 to i64
  %arrayidx21.i.11 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.11
  %43 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.11, align 16, !tbaa !27
  br label %if.end.i.11

if.end.i.11:                                      ; preds = %if.then.i.11, %if.end.i.10
  %last.i.sroa.35.2 = phi <4 x i32> [ %43, %if.then.i.11 ], [ %last.i.sroa.35.0, %if.end.i.10 ]
  %add17.i.12 = add nuw nsw i32 %add.i, 1536
  %cmp18.i.12 = icmp ult i32 %add17.i.12, %per_cta
  br i1 %cmp18.i.12, label %if.then.i.12, label %if.end.i.12

if.then.i.12:                                     ; preds = %if.end.i.11
  %add19.i.12 = add i32 %add17.i.12, %mul.i
  %idxprom20.i.12 = zext i32 %add19.i.12 to i64
  %arrayidx21.i.12 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.12
  %44 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.12, align 16, !tbaa !27
  br label %if.end.i.12

if.end.i.12:                                      ; preds = %if.then.i.12, %if.end.i.11
  %last.i.sroa.38.2 = phi <4 x i32> [ %44, %if.then.i.12 ], [ %last.i.sroa.38.0, %if.end.i.11 ]
  %add17.i.13 = add nuw nsw i32 %add.i, 1664
  %cmp18.i.13 = icmp ult i32 %add17.i.13, %per_cta
  br i1 %cmp18.i.13, label %if.then.i.13, label %if.end.i.13

if.then.i.13:                                     ; preds = %if.end.i.12
  %add19.i.13 = add i32 %add17.i.13, %mul.i
  %idxprom20.i.13 = zext i32 %add19.i.13 to i64
  %arrayidx21.i.13 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.13
  %45 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.13, align 16, !tbaa !27
  br label %if.end.i.13

if.end.i.13:                                      ; preds = %if.then.i.13, %if.end.i.12
  %last.i.sroa.41.2 = phi <4 x i32> [ %45, %if.then.i.13 ], [ %last.i.sroa.41.0, %if.end.i.12 ]
  %add17.i.14 = add nuw nsw i32 %add.i, 1792
  %cmp18.i.14 = icmp ult i32 %add17.i.14, %per_cta
  br i1 %cmp18.i.14, label %if.then.i.14, label %if.end.i.14

if.then.i.14:                                     ; preds = %if.end.i.13
  %add19.i.14 = add i32 %add17.i.14, %mul.i
  %idxprom20.i.14 = zext i32 %add19.i.14 to i64
  %arrayidx21.i.14 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.14
  %46 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.14, align 16, !tbaa !27
  br label %if.end.i.14

if.end.i.14:                                      ; preds = %if.then.i.14, %if.end.i.13
  %last.i.sroa.44.2 = phi <4 x i32> [ %46, %if.then.i.14 ], [ %last.i.sroa.44.0, %if.end.i.13 ]
  %add17.i.15 = add nuw nsw i32 %add.i, 1920
  %cmp18.i.15 = icmp ult i32 %add17.i.15, %per_cta
  br i1 %cmp18.i.15, label %if.then.i.15, label %if.end.i.15

if.then.i.15:                                     ; preds = %if.end.i.14
  %add19.i.15 = add i32 %add17.i.15, %mul.i
  %idxprom20.i.15 = zext i32 %add19.i.15 to i64
  %arrayidx21.i.15 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.15
  %47 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.15, align 16, !tbaa !27
  br label %if.end.i.15

if.end.i.15:                                      ; preds = %if.then.i.15, %if.end.i.14
  %last.i.sroa.47.2 = phi <4 x i32> [ %47, %if.then.i.15 ], [ %last.i.sroa.47.0, %if.end.i.14 ]
  %add17.i.16 = or disjoint i32 %add.i, 2048
  %cmp18.i.16 = icmp ult i32 %add17.i.16, %per_cta
  br i1 %cmp18.i.16, label %if.then.i.16, label %if.end.i.16

if.then.i.16:                                     ; preds = %if.end.i.15
  %add19.i.16 = add i32 %add17.i.16, %mul.i
  %idxprom20.i.16 = zext i32 %add19.i.16 to i64
  %arrayidx21.i.16 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.16
  %48 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.16, align 16, !tbaa !27
  br label %if.end.i.16

if.end.i.16:                                      ; preds = %if.then.i.16, %if.end.i.15
  %last.i.sroa.50.2 = phi <4 x i32> [ %48, %if.then.i.16 ], [ %last.i.sroa.50.0, %if.end.i.15 ]
  %add17.i.17 = add nuw nsw i32 %add.i, 2176
  %cmp18.i.17 = icmp ult i32 %add17.i.17, %per_cta
  br i1 %cmp18.i.17, label %if.then.i.17, label %if.end.i.17

if.then.i.17:                                     ; preds = %if.end.i.16
  %add19.i.17 = add i32 %add17.i.17, %mul.i
  %idxprom20.i.17 = zext i32 %add19.i.17 to i64
  %arrayidx21.i.17 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.17
  %49 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.17, align 16, !tbaa !27
  br label %if.end.i.17

if.end.i.17:                                      ; preds = %if.then.i.17, %if.end.i.16
  %last.i.sroa.53.2 = phi <4 x i32> [ %49, %if.then.i.17 ], [ %last.i.sroa.53.0, %if.end.i.16 ]
  %add17.i.18 = add nuw nsw i32 %add.i, 2304
  %cmp18.i.18 = icmp ult i32 %add17.i.18, %per_cta
  br i1 %cmp18.i.18, label %if.then.i.18, label %if.end.i.18

if.then.i.18:                                     ; preds = %if.end.i.17
  %add19.i.18 = add i32 %add17.i.18, %mul.i
  %idxprom20.i.18 = zext i32 %add19.i.18 to i64
  %arrayidx21.i.18 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.18
  %50 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.18, align 16, !tbaa !27
  br label %if.end.i.18

if.end.i.18:                                      ; preds = %if.then.i.18, %if.end.i.17
  %last.i.sroa.56.2 = phi <4 x i32> [ %50, %if.then.i.18 ], [ %last.i.sroa.56.0, %if.end.i.17 ]
  %add17.i.19 = add nuw nsw i32 %add.i, 2432
  %cmp18.i.19 = icmp ult i32 %add17.i.19, %per_cta
  br i1 %cmp18.i.19, label %if.then.i.19, label %if.end.i.19

if.then.i.19:                                     ; preds = %if.end.i.18
  %add19.i.19 = add i32 %add17.i.19, %mul.i
  %idxprom20.i.19 = zext i32 %add19.i.19 to i64
  %arrayidx21.i.19 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.19
  %51 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.19, align 16, !tbaa !27
  br label %if.end.i.19

if.end.i.19:                                      ; preds = %if.then.i.19, %if.end.i.18
  %last.i.sroa.59.2 = phi <4 x i32> [ %51, %if.then.i.19 ], [ %last.i.sroa.59.0, %if.end.i.18 ]
  %add17.i.20 = add nuw nsw i32 %add.i, 2560
  %cmp18.i.20 = icmp ult i32 %add17.i.20, %per_cta
  br i1 %cmp18.i.20, label %if.then.i.20, label %if.end.i.20

if.then.i.20:                                     ; preds = %if.end.i.19
  %add19.i.20 = add i32 %add17.i.20, %mul.i
  %idxprom20.i.20 = zext i32 %add19.i.20 to i64
  %arrayidx21.i.20 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.20
  %52 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.20, align 16, !tbaa !27
  br label %if.end.i.20

if.end.i.20:                                      ; preds = %if.then.i.20, %if.end.i.19
  %last.i.sroa.62.2 = phi <4 x i32> [ %52, %if.then.i.20 ], [ %last.i.sroa.62.0, %if.end.i.19 ]
  %add17.i.21 = add nuw nsw i32 %add.i, 2688
  %cmp18.i.21 = icmp ult i32 %add17.i.21, %per_cta
  br i1 %cmp18.i.21, label %if.then.i.21, label %if.end.i.21

if.then.i.21:                                     ; preds = %if.end.i.20
  %add19.i.21 = add i32 %add17.i.21, %mul.i
  %idxprom20.i.21 = zext i32 %add19.i.21 to i64
  %arrayidx21.i.21 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.21
  %53 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.21, align 16, !tbaa !27
  br label %if.end.i.21

if.end.i.21:                                      ; preds = %if.then.i.21, %if.end.i.20
  %last.i.sroa.65.2 = phi <4 x i32> [ %53, %if.then.i.21 ], [ %last.i.sroa.65.0, %if.end.i.20 ]
  %add17.i.22 = add nuw nsw i32 %add.i, 2816
  %cmp18.i.22 = icmp ult i32 %add17.i.22, %per_cta
  br i1 %cmp18.i.22, label %if.then.i.22, label %if.end.i.22

if.then.i.22:                                     ; preds = %if.end.i.21
  %add19.i.22 = add i32 %add17.i.22, %mul.i
  %idxprom20.i.22 = zext i32 %add19.i.22 to i64
  %arrayidx21.i.22 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.22
  %54 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.22, align 16, !tbaa !27
  br label %if.end.i.22

if.end.i.22:                                      ; preds = %if.then.i.22, %if.end.i.21
  %last.i.sroa.68.2 = phi <4 x i32> [ %54, %if.then.i.22 ], [ %last.i.sroa.68.0, %if.end.i.21 ]
  %add17.i.23 = add nuw nsw i32 %add.i, 2944
  %cmp18.i.23 = icmp ult i32 %add17.i.23, %per_cta
  br i1 %cmp18.i.23, label %if.then.i.23, label %if.end.i.23

if.then.i.23:                                     ; preds = %if.end.i.22
  %add19.i.23 = add i32 %add17.i.23, %mul.i
  %idxprom20.i.23 = zext i32 %add19.i.23 to i64
  %arrayidx21.i.23 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.23
  %55 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.23, align 16, !tbaa !27
  br label %if.end.i.23

if.end.i.23:                                      ; preds = %if.then.i.23, %if.end.i.22
  %last.i.sroa.71.2 = phi <4 x i32> [ %55, %if.then.i.23 ], [ %last.i.sroa.71.0, %if.end.i.22 ]
  %add17.i.24 = or disjoint i32 %add.i, 3072
  %cmp18.i.24 = icmp ult i32 %add17.i.24, %per_cta
  br i1 %cmp18.i.24, label %if.then.i.24, label %if.end.i.24

if.then.i.24:                                     ; preds = %if.end.i.23
  %add19.i.24 = add i32 %add17.i.24, %mul.i
  %idxprom20.i.24 = zext i32 %add19.i.24 to i64
  %arrayidx21.i.24 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.24
  %56 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.24, align 16, !tbaa !27
  br label %if.end.i.24

if.end.i.24:                                      ; preds = %if.then.i.24, %if.end.i.23
  %last.i.sroa.74.2 = phi <4 x i32> [ %56, %if.then.i.24 ], [ %last.i.sroa.74.0, %if.end.i.23 ]
  %add17.i.25 = add i32 %add.i, 3200
  %cmp18.i.25 = icmp ult i32 %add17.i.25, %per_cta
  br i1 %cmp18.i.25, label %if.then.i.25, label %if.end.i.25

if.then.i.25:                                     ; preds = %if.end.i.24
  %add19.i.25 = add i32 %add17.i.25, %mul.i
  %idxprom20.i.25 = zext i32 %add19.i.25 to i64
  %arrayidx21.i.25 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.25
  %57 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.25, align 16, !tbaa !27
  br label %if.end.i.25

if.end.i.25:                                      ; preds = %if.then.i.25, %if.end.i.24
  %last.i.sroa.77.2 = phi <4 x i32> [ %57, %if.then.i.25 ], [ %last.i.sroa.77.0, %if.end.i.24 ]
  %add17.i.26 = add i32 %add.i, 3328
  %cmp18.i.26 = icmp ult i32 %add17.i.26, %per_cta
  br i1 %cmp18.i.26, label %if.then.i.26, label %if.end.i.26

if.then.i.26:                                     ; preds = %if.end.i.25
  %add19.i.26 = add i32 %add17.i.26, %mul.i
  %idxprom20.i.26 = zext i32 %add19.i.26 to i64
  %arrayidx21.i.26 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.26
  %58 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.26, align 16, !tbaa !27
  br label %if.end.i.26

if.end.i.26:                                      ; preds = %if.then.i.26, %if.end.i.25
  %last.i.sroa.80.2 = phi <4 x i32> [ %58, %if.then.i.26 ], [ %last.i.sroa.80.0, %if.end.i.25 ]
  %add17.i.27 = add i32 %add.i, 3456
  %cmp18.i.27 = icmp ult i32 %add17.i.27, %per_cta
  br i1 %cmp18.i.27, label %if.then.i.27, label %if.end.i.27

if.then.i.27:                                     ; preds = %if.end.i.26
  %add19.i.27 = add i32 %add17.i.27, %mul.i
  %idxprom20.i.27 = zext i32 %add19.i.27 to i64
  %arrayidx21.i.27 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.27
  %59 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.27, align 16, !tbaa !27
  br label %if.end.i.27

if.end.i.27:                                      ; preds = %if.then.i.27, %if.end.i.26
  %last.i.sroa.83.2 = phi <4 x i32> [ %59, %if.then.i.27 ], [ %last.i.sroa.83.0, %if.end.i.26 ]
  %add17.i.28 = add i32 %add.i, 3584
  %cmp18.i.28 = icmp ult i32 %add17.i.28, %per_cta
  br i1 %cmp18.i.28, label %if.then.i.28, label %if.end.i.28

if.then.i.28:                                     ; preds = %if.end.i.27
  %add19.i.28 = add i32 %add17.i.28, %mul.i
  %idxprom20.i.28 = zext i32 %add19.i.28 to i64
  %arrayidx21.i.28 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.28
  %60 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.28, align 16, !tbaa !27
  br label %if.end.i.28

if.end.i.28:                                      ; preds = %if.then.i.28, %if.end.i.27
  %last.i.sroa.86.2 = phi <4 x i32> [ %60, %if.then.i.28 ], [ %last.i.sroa.86.0, %if.end.i.27 ]
  %add17.i.29 = add i32 %add.i, 3712
  %cmp18.i.29 = icmp ult i32 %add17.i.29, %per_cta
  br i1 %cmp18.i.29, label %if.then.i.29, label %if.end.i.29

if.then.i.29:                                     ; preds = %if.end.i.28
  %add19.i.29 = add i32 %add17.i.29, %mul.i
  %idxprom20.i.29 = zext i32 %add19.i.29 to i64
  %arrayidx21.i.29 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.29
  %61 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.29, align 16, !tbaa !27
  br label %if.end.i.29

if.end.i.29:                                      ; preds = %if.then.i.29, %if.end.i.28
  %last.i.sroa.89.2 = phi <4 x i32> [ %61, %if.then.i.29 ], [ %last.i.sroa.89.0, %if.end.i.28 ]
  %add17.i.30 = add i32 %add.i, 3840
  %cmp18.i.30 = icmp ult i32 %add17.i.30, %per_cta
  br i1 %cmp18.i.30, label %if.then.i.30, label %if.end.i.30

if.then.i.30:                                     ; preds = %if.end.i.29
  %add19.i.30 = add i32 %add17.i.30, %mul.i
  %idxprom20.i.30 = zext i32 %add19.i.30 to i64
  %arrayidx21.i.30 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.30
  %62 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.30, align 16, !tbaa !27
  br label %if.end.i.30

if.end.i.30:                                      ; preds = %if.then.i.30, %if.end.i.29
  %last.i.sroa.92.2 = phi <4 x i32> [ %62, %if.then.i.30 ], [ %last.i.sroa.92.0, %if.end.i.29 ]
  %add17.i.31 = add i32 %add.i, 3968
  %cmp18.i.31 = icmp ult i32 %add17.i.31, %per_cta
  br i1 %cmp18.i.31, label %if.then.i.31, label %if.end.i.31

if.then.i.31:                                     ; preds = %if.end.i.30
  %add19.i.31 = add i32 %add17.i.31, %mul.i
  %idxprom20.i.31 = zext i32 %add19.i.31 to i64
  %arrayidx21.i.31 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.31
  %63 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.31, align 16, !tbaa !27
  br label %if.end.i.31

if.end.i.31:                                      ; preds = %if.then.i.31, %if.end.i.30
  %last.i.sroa.95.2 = phi <4 x i32> [ %63, %if.then.i.31 ], [ %last.i.sroa.95.0, %if.end.i.30 ]
  %add28.i = add i32 %base.0.i6, 4096
  %cmp7.i = icmp ult i32 %add28.i, %per_cta
  br i1 %cmp7.i, label %for.cond11.i.preheader, label %for.cond34.i.preheader.loopexit, !llvm.loop !39
}

; Function Attrs: convergent mustprogress norecurse nounwind
define protected metaxgpu_kernel void @_Z12ceiling_readILi128ELi32EEvPVKDv4_jPS0_jjPj(ptr addrspace(1) noundef %input.coerce, ptr addrspace(1) nocapture noundef writeonly %output.coerce, i32 noundef %per_cta, i32 noundef %repeats, ptr addrspace(1) noundef %overlap.coerce) local_unnamed_addr #7 comdat {
entry:
  %cmp.not = icmp eq ptr addrspace(1) %overlap.coerce, null
  br i1 %cmp.not, label %if.end10, label %if.then

if.then:                                          ; preds = %entry
  %0 = tail call noundef range(i32 0, 1024) i32 @llvm.mxc.thread.id.x(), !range !26
  %cmp4 = icmp eq i32 %0, 0
  br i1 %cmp4, label %if.end.i27, label %if.end

if.end.i27:                                       ; preds = %if.then
  %1 = atomicrmw add ptr addrspace(1) %overlap.coerce, i32 1 syncscope("device-one-as") monotonic, align 4, !argrelate !31
  %add = add i32 %1, 1
  %add.ptr = getelementptr inbounds i8, ptr addrspace(1) %overlap.coerce, i64 4
  %2 = atomicrmw umax ptr addrspace(1) %add.ptr, i32 %add syncscope("device-one-as") monotonic, align 4, !argrelate !31
  %add.ptr8 = getelementptr inbounds i8, ptr addrspace(1) %overlap.coerce, i64 8
  %3 = atomicrmw add ptr addrspace(1) %add.ptr8, i32 1 syncscope("device-one-as") monotonic, align 4, !argrelate !31
  br label %if.end

if.end:                                           ; preds = %if.end.i27, %if.then
  fence syncscope("block") release
  tail call void @llvm.mxc.barrier()
  fence syncscope("block") acquire
  br label %if.end10

if.end10:                                         ; preds = %if.end, %entry
  %4 = tail call noundef range(i32 0, 2147483647) i32 @llvm.mxc.block.id.x(), !range !15
  %mul.i = mul i32 %4, %per_cta
  %cmp2.i50.not = icmp eq i32 %repeats, 0
  br i1 %cmp2.i50.not, label %if.end10.for.cond34.i.preheader_crit_edge, label %for.cond6.i.preheader.lr.ph

if.end10.for.cond34.i.preheader_crit_edge:        ; preds = %if.end10
  %.pre = tail call noundef range(i32 0, 1024) i32 @llvm.mxc.thread.id.x(), !range !26
  br label %for.cond34.i.preheader

for.cond6.i.preheader.lr.ph:                      ; preds = %if.end10
  %cmp7.i48.not = icmp eq i32 %per_cta, 0
  %5 = tail call range(i32 0, 1024) i32 @llvm.mxc.thread.id.x(), !range !26
  br i1 %cmp7.i48.not, label %for.cond34.i.preheader, label %for.cond6.i.preheader.us

for.cond6.i.preheader.us:                         ; preds = %for.cond6.i.preheader.lr.ph, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us
  %last.i.sroa.95.0 = phi <4 x i32> [ %last.i.sroa.95.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.92.0 = phi <4 x i32> [ %last.i.sroa.92.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.89.0 = phi <4 x i32> [ %last.i.sroa.89.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.86.0 = phi <4 x i32> [ %last.i.sroa.86.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.83.0 = phi <4 x i32> [ %last.i.sroa.83.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.80.0 = phi <4 x i32> [ %last.i.sroa.80.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.77.0 = phi <4 x i32> [ %last.i.sroa.77.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.74.0 = phi <4 x i32> [ %last.i.sroa.74.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.71.0 = phi <4 x i32> [ %last.i.sroa.71.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.68.0 = phi <4 x i32> [ %last.i.sroa.68.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.65.0 = phi <4 x i32> [ %last.i.sroa.65.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.62.0 = phi <4 x i32> [ %last.i.sroa.62.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.59.0 = phi <4 x i32> [ %last.i.sroa.59.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.56.0 = phi <4 x i32> [ %last.i.sroa.56.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.53.0 = phi <4 x i32> [ %last.i.sroa.53.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.50.0 = phi <4 x i32> [ %last.i.sroa.50.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.47.0 = phi <4 x i32> [ %last.i.sroa.47.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.44.0 = phi <4 x i32> [ %last.i.sroa.44.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.41.0 = phi <4 x i32> [ %last.i.sroa.41.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.38.0 = phi <4 x i32> [ %last.i.sroa.38.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.35.0 = phi <4 x i32> [ %last.i.sroa.35.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.32.0 = phi <4 x i32> [ %last.i.sroa.32.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.29.0 = phi <4 x i32> [ %last.i.sroa.29.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.26.0 = phi <4 x i32> [ %last.i.sroa.26.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.23.0 = phi <4 x i32> [ %last.i.sroa.23.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.20.0 = phi <4 x i32> [ %last.i.sroa.20.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.17.0 = phi <4 x i32> [ %last.i.sroa.17.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.14.0 = phi <4 x i32> [ %last.i.sroa.14.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.11.0 = phi <4 x i32> [ %last.i.sroa.11.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.8.0 = phi <4 x i32> [ %last.i.sroa.8.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.5.0 = phi <4 x i32> [ %last.i.sroa.5.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.0.0 = phi <4 x i32> [ %last.i.sroa.0.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %r.0.i51.us = phi i32 [ %inc31.i.us, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ 0, %for.cond6.i.preheader.lr.ph ]
  br label %for.cond11.i.preheader.us

if.then.i.us:                                     ; preds = %for.cond11.i.preheader.us
  %add19.i.us = add i32 %add.i.us, %mul.i
  %idxprom20.i.us = zext i32 %add19.i.us to i64
  %arrayidx21.i.us = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us
  %6 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us, align 16, !tbaa !27
  br label %if.end.i.us

if.end.i.us:                                      ; preds = %if.then.i.us, %for.cond11.i.preheader.us
  %last.i.sroa.0.1 = phi <4 x i32> [ %6, %if.then.i.us ], [ %last.i.sroa.0.2, %for.cond11.i.preheader.us ]
  %add17.i.us.1 = add nuw nsw i32 %add.i.us, 128
  %cmp18.i.us.1 = icmp ult i32 %add17.i.us.1, %per_cta
  br i1 %cmp18.i.us.1, label %if.then.i.us.1, label %if.end.i.us.1

if.then.i.us.1:                                   ; preds = %if.end.i.us
  %add19.i.us.1 = add i32 %add17.i.us.1, %mul.i
  %idxprom20.i.us.1 = zext i32 %add19.i.us.1 to i64
  %arrayidx21.i.us.1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.1
  %7 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.1, align 16, !tbaa !27
  br label %if.end.i.us.1

if.end.i.us.1:                                    ; preds = %if.then.i.us.1, %if.end.i.us
  %last.i.sroa.5.1 = phi <4 x i32> [ %7, %if.then.i.us.1 ], [ %last.i.sroa.5.2, %if.end.i.us ]
  %add17.i.us.2 = add nuw nsw i32 %add.i.us, 256
  %cmp18.i.us.2 = icmp ult i32 %add17.i.us.2, %per_cta
  br i1 %cmp18.i.us.2, label %if.then.i.us.2, label %if.end.i.us.2

if.then.i.us.2:                                   ; preds = %if.end.i.us.1
  %add19.i.us.2 = add i32 %add17.i.us.2, %mul.i
  %idxprom20.i.us.2 = zext i32 %add19.i.us.2 to i64
  %arrayidx21.i.us.2 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.2
  %8 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.2, align 16, !tbaa !27
  br label %if.end.i.us.2

if.end.i.us.2:                                    ; preds = %if.then.i.us.2, %if.end.i.us.1
  %last.i.sroa.8.1 = phi <4 x i32> [ %8, %if.then.i.us.2 ], [ %last.i.sroa.8.2, %if.end.i.us.1 ]
  %add17.i.us.3 = add nuw nsw i32 %add.i.us, 384
  %cmp18.i.us.3 = icmp ult i32 %add17.i.us.3, %per_cta
  br i1 %cmp18.i.us.3, label %if.then.i.us.3, label %if.end.i.us.3

if.then.i.us.3:                                   ; preds = %if.end.i.us.2
  %add19.i.us.3 = add i32 %add17.i.us.3, %mul.i
  %idxprom20.i.us.3 = zext i32 %add19.i.us.3 to i64
  %arrayidx21.i.us.3 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.3
  %9 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.3, align 16, !tbaa !27
  br label %if.end.i.us.3

if.end.i.us.3:                                    ; preds = %if.then.i.us.3, %if.end.i.us.2
  %last.i.sroa.11.1 = phi <4 x i32> [ %9, %if.then.i.us.3 ], [ %last.i.sroa.11.2, %if.end.i.us.2 ]
  %add17.i.us.4 = add nuw nsw i32 %add.i.us, 512
  %cmp18.i.us.4 = icmp ult i32 %add17.i.us.4, %per_cta
  br i1 %cmp18.i.us.4, label %if.then.i.us.4, label %if.end.i.us.4

if.then.i.us.4:                                   ; preds = %if.end.i.us.3
  %add19.i.us.4 = add i32 %add17.i.us.4, %mul.i
  %idxprom20.i.us.4 = zext i32 %add19.i.us.4 to i64
  %arrayidx21.i.us.4 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.4
  %10 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.4, align 16, !tbaa !27
  br label %if.end.i.us.4

if.end.i.us.4:                                    ; preds = %if.then.i.us.4, %if.end.i.us.3
  %last.i.sroa.14.1 = phi <4 x i32> [ %10, %if.then.i.us.4 ], [ %last.i.sroa.14.2, %if.end.i.us.3 ]
  %add17.i.us.5 = add nuw nsw i32 %add.i.us, 640
  %cmp18.i.us.5 = icmp ult i32 %add17.i.us.5, %per_cta
  br i1 %cmp18.i.us.5, label %if.then.i.us.5, label %if.end.i.us.5

if.then.i.us.5:                                   ; preds = %if.end.i.us.4
  %add19.i.us.5 = add i32 %add17.i.us.5, %mul.i
  %idxprom20.i.us.5 = zext i32 %add19.i.us.5 to i64
  %arrayidx21.i.us.5 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.5
  %11 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.5, align 16, !tbaa !27
  br label %if.end.i.us.5

if.end.i.us.5:                                    ; preds = %if.then.i.us.5, %if.end.i.us.4
  %last.i.sroa.17.1 = phi <4 x i32> [ %11, %if.then.i.us.5 ], [ %last.i.sroa.17.2, %if.end.i.us.4 ]
  %add17.i.us.6 = add nuw nsw i32 %add.i.us, 768
  %cmp18.i.us.6 = icmp ult i32 %add17.i.us.6, %per_cta
  br i1 %cmp18.i.us.6, label %if.then.i.us.6, label %if.end.i.us.6

if.then.i.us.6:                                   ; preds = %if.end.i.us.5
  %add19.i.us.6 = add i32 %add17.i.us.6, %mul.i
  %idxprom20.i.us.6 = zext i32 %add19.i.us.6 to i64
  %arrayidx21.i.us.6 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.6
  %12 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.6, align 16, !tbaa !27
  br label %if.end.i.us.6

if.end.i.us.6:                                    ; preds = %if.then.i.us.6, %if.end.i.us.5
  %last.i.sroa.20.1 = phi <4 x i32> [ %12, %if.then.i.us.6 ], [ %last.i.sroa.20.2, %if.end.i.us.5 ]
  %add17.i.us.7 = add nuw nsw i32 %add.i.us, 896
  %cmp18.i.us.7 = icmp ult i32 %add17.i.us.7, %per_cta
  br i1 %cmp18.i.us.7, label %if.then.i.us.7, label %if.end.i.us.7

if.then.i.us.7:                                   ; preds = %if.end.i.us.6
  %add19.i.us.7 = add i32 %add17.i.us.7, %mul.i
  %idxprom20.i.us.7 = zext i32 %add19.i.us.7 to i64
  %arrayidx21.i.us.7 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.7
  %13 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.7, align 16, !tbaa !27
  br label %if.end.i.us.7

if.end.i.us.7:                                    ; preds = %if.then.i.us.7, %if.end.i.us.6
  %last.i.sroa.23.1 = phi <4 x i32> [ %13, %if.then.i.us.7 ], [ %last.i.sroa.23.2, %if.end.i.us.6 ]
  %add17.i.us.8 = or disjoint i32 %add.i.us, 1024
  %cmp18.i.us.8 = icmp ult i32 %add17.i.us.8, %per_cta
  br i1 %cmp18.i.us.8, label %if.then.i.us.8, label %if.end.i.us.8

if.then.i.us.8:                                   ; preds = %if.end.i.us.7
  %add19.i.us.8 = add i32 %add17.i.us.8, %mul.i
  %idxprom20.i.us.8 = zext i32 %add19.i.us.8 to i64
  %arrayidx21.i.us.8 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.8
  %14 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.8, align 16, !tbaa !27
  br label %if.end.i.us.8

if.end.i.us.8:                                    ; preds = %if.then.i.us.8, %if.end.i.us.7
  %last.i.sroa.26.1 = phi <4 x i32> [ %14, %if.then.i.us.8 ], [ %last.i.sroa.26.2, %if.end.i.us.7 ]
  %add17.i.us.9 = add nuw nsw i32 %add.i.us, 1152
  %cmp18.i.us.9 = icmp ult i32 %add17.i.us.9, %per_cta
  br i1 %cmp18.i.us.9, label %if.then.i.us.9, label %if.end.i.us.9

if.then.i.us.9:                                   ; preds = %if.end.i.us.8
  %add19.i.us.9 = add i32 %add17.i.us.9, %mul.i
  %idxprom20.i.us.9 = zext i32 %add19.i.us.9 to i64
  %arrayidx21.i.us.9 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.9
  %15 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.9, align 16, !tbaa !27
  br label %if.end.i.us.9

if.end.i.us.9:                                    ; preds = %if.then.i.us.9, %if.end.i.us.8
  %last.i.sroa.29.1 = phi <4 x i32> [ %15, %if.then.i.us.9 ], [ %last.i.sroa.29.2, %if.end.i.us.8 ]
  %add17.i.us.10 = add nuw nsw i32 %add.i.us, 1280
  %cmp18.i.us.10 = icmp ult i32 %add17.i.us.10, %per_cta
  br i1 %cmp18.i.us.10, label %if.then.i.us.10, label %if.end.i.us.10

if.then.i.us.10:                                  ; preds = %if.end.i.us.9
  %add19.i.us.10 = add i32 %add17.i.us.10, %mul.i
  %idxprom20.i.us.10 = zext i32 %add19.i.us.10 to i64
  %arrayidx21.i.us.10 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.10
  %16 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.10, align 16, !tbaa !27
  br label %if.end.i.us.10

if.end.i.us.10:                                   ; preds = %if.then.i.us.10, %if.end.i.us.9
  %last.i.sroa.32.1 = phi <4 x i32> [ %16, %if.then.i.us.10 ], [ %last.i.sroa.32.2, %if.end.i.us.9 ]
  %add17.i.us.11 = add nuw nsw i32 %add.i.us, 1408
  %cmp18.i.us.11 = icmp ult i32 %add17.i.us.11, %per_cta
  br i1 %cmp18.i.us.11, label %if.then.i.us.11, label %if.end.i.us.11

if.then.i.us.11:                                  ; preds = %if.end.i.us.10
  %add19.i.us.11 = add i32 %add17.i.us.11, %mul.i
  %idxprom20.i.us.11 = zext i32 %add19.i.us.11 to i64
  %arrayidx21.i.us.11 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.11
  %17 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.11, align 16, !tbaa !27
  br label %if.end.i.us.11

if.end.i.us.11:                                   ; preds = %if.then.i.us.11, %if.end.i.us.10
  %last.i.sroa.35.1 = phi <4 x i32> [ %17, %if.then.i.us.11 ], [ %last.i.sroa.35.2, %if.end.i.us.10 ]
  %add17.i.us.12 = add nuw nsw i32 %add.i.us, 1536
  %cmp18.i.us.12 = icmp ult i32 %add17.i.us.12, %per_cta
  br i1 %cmp18.i.us.12, label %if.then.i.us.12, label %if.end.i.us.12

if.then.i.us.12:                                  ; preds = %if.end.i.us.11
  %add19.i.us.12 = add i32 %add17.i.us.12, %mul.i
  %idxprom20.i.us.12 = zext i32 %add19.i.us.12 to i64
  %arrayidx21.i.us.12 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.12
  %18 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.12, align 16, !tbaa !27
  br label %if.end.i.us.12

if.end.i.us.12:                                   ; preds = %if.then.i.us.12, %if.end.i.us.11
  %last.i.sroa.38.1 = phi <4 x i32> [ %18, %if.then.i.us.12 ], [ %last.i.sroa.38.2, %if.end.i.us.11 ]
  %add17.i.us.13 = add nuw nsw i32 %add.i.us, 1664
  %cmp18.i.us.13 = icmp ult i32 %add17.i.us.13, %per_cta
  br i1 %cmp18.i.us.13, label %if.then.i.us.13, label %if.end.i.us.13

if.then.i.us.13:                                  ; preds = %if.end.i.us.12
  %add19.i.us.13 = add i32 %add17.i.us.13, %mul.i
  %idxprom20.i.us.13 = zext i32 %add19.i.us.13 to i64
  %arrayidx21.i.us.13 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.13
  %19 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.13, align 16, !tbaa !27
  br label %if.end.i.us.13

if.end.i.us.13:                                   ; preds = %if.then.i.us.13, %if.end.i.us.12
  %last.i.sroa.41.1 = phi <4 x i32> [ %19, %if.then.i.us.13 ], [ %last.i.sroa.41.2, %if.end.i.us.12 ]
  %add17.i.us.14 = add nuw nsw i32 %add.i.us, 1792
  %cmp18.i.us.14 = icmp ult i32 %add17.i.us.14, %per_cta
  br i1 %cmp18.i.us.14, label %if.then.i.us.14, label %if.end.i.us.14

if.then.i.us.14:                                  ; preds = %if.end.i.us.13
  %add19.i.us.14 = add i32 %add17.i.us.14, %mul.i
  %idxprom20.i.us.14 = zext i32 %add19.i.us.14 to i64
  %arrayidx21.i.us.14 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.14
  %20 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.14, align 16, !tbaa !27
  br label %if.end.i.us.14

if.end.i.us.14:                                   ; preds = %if.then.i.us.14, %if.end.i.us.13
  %last.i.sroa.44.1 = phi <4 x i32> [ %20, %if.then.i.us.14 ], [ %last.i.sroa.44.2, %if.end.i.us.13 ]
  %add17.i.us.15 = add nuw nsw i32 %add.i.us, 1920
  %cmp18.i.us.15 = icmp ult i32 %add17.i.us.15, %per_cta
  br i1 %cmp18.i.us.15, label %if.then.i.us.15, label %if.end.i.us.15

if.then.i.us.15:                                  ; preds = %if.end.i.us.14
  %add19.i.us.15 = add i32 %add17.i.us.15, %mul.i
  %idxprom20.i.us.15 = zext i32 %add19.i.us.15 to i64
  %arrayidx21.i.us.15 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.15
  %21 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.15, align 16, !tbaa !27
  br label %if.end.i.us.15

if.end.i.us.15:                                   ; preds = %if.then.i.us.15, %if.end.i.us.14
  %last.i.sroa.47.1 = phi <4 x i32> [ %21, %if.then.i.us.15 ], [ %last.i.sroa.47.2, %if.end.i.us.14 ]
  %add17.i.us.16 = or disjoint i32 %add.i.us, 2048
  %cmp18.i.us.16 = icmp ult i32 %add17.i.us.16, %per_cta
  br i1 %cmp18.i.us.16, label %if.then.i.us.16, label %if.end.i.us.16

if.then.i.us.16:                                  ; preds = %if.end.i.us.15
  %add19.i.us.16 = add i32 %add17.i.us.16, %mul.i
  %idxprom20.i.us.16 = zext i32 %add19.i.us.16 to i64
  %arrayidx21.i.us.16 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.16
  %22 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.16, align 16, !tbaa !27
  br label %if.end.i.us.16

if.end.i.us.16:                                   ; preds = %if.then.i.us.16, %if.end.i.us.15
  %last.i.sroa.50.1 = phi <4 x i32> [ %22, %if.then.i.us.16 ], [ %last.i.sroa.50.2, %if.end.i.us.15 ]
  %add17.i.us.17 = add nuw nsw i32 %add.i.us, 2176
  %cmp18.i.us.17 = icmp ult i32 %add17.i.us.17, %per_cta
  br i1 %cmp18.i.us.17, label %if.then.i.us.17, label %if.end.i.us.17

if.then.i.us.17:                                  ; preds = %if.end.i.us.16
  %add19.i.us.17 = add i32 %add17.i.us.17, %mul.i
  %idxprom20.i.us.17 = zext i32 %add19.i.us.17 to i64
  %arrayidx21.i.us.17 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.17
  %23 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.17, align 16, !tbaa !27
  br label %if.end.i.us.17

if.end.i.us.17:                                   ; preds = %if.then.i.us.17, %if.end.i.us.16
  %last.i.sroa.53.1 = phi <4 x i32> [ %23, %if.then.i.us.17 ], [ %last.i.sroa.53.2, %if.end.i.us.16 ]
  %add17.i.us.18 = add nuw nsw i32 %add.i.us, 2304
  %cmp18.i.us.18 = icmp ult i32 %add17.i.us.18, %per_cta
  br i1 %cmp18.i.us.18, label %if.then.i.us.18, label %if.end.i.us.18

if.then.i.us.18:                                  ; preds = %if.end.i.us.17
  %add19.i.us.18 = add i32 %add17.i.us.18, %mul.i
  %idxprom20.i.us.18 = zext i32 %add19.i.us.18 to i64
  %arrayidx21.i.us.18 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.18
  %24 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.18, align 16, !tbaa !27
  br label %if.end.i.us.18

if.end.i.us.18:                                   ; preds = %if.then.i.us.18, %if.end.i.us.17
  %last.i.sroa.56.1 = phi <4 x i32> [ %24, %if.then.i.us.18 ], [ %last.i.sroa.56.2, %if.end.i.us.17 ]
  %add17.i.us.19 = add nuw nsw i32 %add.i.us, 2432
  %cmp18.i.us.19 = icmp ult i32 %add17.i.us.19, %per_cta
  br i1 %cmp18.i.us.19, label %if.then.i.us.19, label %if.end.i.us.19

if.then.i.us.19:                                  ; preds = %if.end.i.us.18
  %add19.i.us.19 = add i32 %add17.i.us.19, %mul.i
  %idxprom20.i.us.19 = zext i32 %add19.i.us.19 to i64
  %arrayidx21.i.us.19 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.19
  %25 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.19, align 16, !tbaa !27
  br label %if.end.i.us.19

if.end.i.us.19:                                   ; preds = %if.then.i.us.19, %if.end.i.us.18
  %last.i.sroa.59.1 = phi <4 x i32> [ %25, %if.then.i.us.19 ], [ %last.i.sroa.59.2, %if.end.i.us.18 ]
  %add17.i.us.20 = add nuw nsw i32 %add.i.us, 2560
  %cmp18.i.us.20 = icmp ult i32 %add17.i.us.20, %per_cta
  br i1 %cmp18.i.us.20, label %if.then.i.us.20, label %if.end.i.us.20

if.then.i.us.20:                                  ; preds = %if.end.i.us.19
  %add19.i.us.20 = add i32 %add17.i.us.20, %mul.i
  %idxprom20.i.us.20 = zext i32 %add19.i.us.20 to i64
  %arrayidx21.i.us.20 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.20
  %26 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.20, align 16, !tbaa !27
  br label %if.end.i.us.20

if.end.i.us.20:                                   ; preds = %if.then.i.us.20, %if.end.i.us.19
  %last.i.sroa.62.1 = phi <4 x i32> [ %26, %if.then.i.us.20 ], [ %last.i.sroa.62.2, %if.end.i.us.19 ]
  %add17.i.us.21 = add nuw nsw i32 %add.i.us, 2688
  %cmp18.i.us.21 = icmp ult i32 %add17.i.us.21, %per_cta
  br i1 %cmp18.i.us.21, label %if.then.i.us.21, label %if.end.i.us.21

if.then.i.us.21:                                  ; preds = %if.end.i.us.20
  %add19.i.us.21 = add i32 %add17.i.us.21, %mul.i
  %idxprom20.i.us.21 = zext i32 %add19.i.us.21 to i64
  %arrayidx21.i.us.21 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.21
  %27 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.21, align 16, !tbaa !27
  br label %if.end.i.us.21

if.end.i.us.21:                                   ; preds = %if.then.i.us.21, %if.end.i.us.20
  %last.i.sroa.65.1 = phi <4 x i32> [ %27, %if.then.i.us.21 ], [ %last.i.sroa.65.2, %if.end.i.us.20 ]
  %add17.i.us.22 = add nuw nsw i32 %add.i.us, 2816
  %cmp18.i.us.22 = icmp ult i32 %add17.i.us.22, %per_cta
  br i1 %cmp18.i.us.22, label %if.then.i.us.22, label %if.end.i.us.22

if.then.i.us.22:                                  ; preds = %if.end.i.us.21
  %add19.i.us.22 = add i32 %add17.i.us.22, %mul.i
  %idxprom20.i.us.22 = zext i32 %add19.i.us.22 to i64
  %arrayidx21.i.us.22 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.22
  %28 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.22, align 16, !tbaa !27
  br label %if.end.i.us.22

if.end.i.us.22:                                   ; preds = %if.then.i.us.22, %if.end.i.us.21
  %last.i.sroa.68.1 = phi <4 x i32> [ %28, %if.then.i.us.22 ], [ %last.i.sroa.68.2, %if.end.i.us.21 ]
  %add17.i.us.23 = add nuw nsw i32 %add.i.us, 2944
  %cmp18.i.us.23 = icmp ult i32 %add17.i.us.23, %per_cta
  br i1 %cmp18.i.us.23, label %if.then.i.us.23, label %if.end.i.us.23

if.then.i.us.23:                                  ; preds = %if.end.i.us.22
  %add19.i.us.23 = add i32 %add17.i.us.23, %mul.i
  %idxprom20.i.us.23 = zext i32 %add19.i.us.23 to i64
  %arrayidx21.i.us.23 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.23
  %29 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.23, align 16, !tbaa !27
  br label %if.end.i.us.23

if.end.i.us.23:                                   ; preds = %if.then.i.us.23, %if.end.i.us.22
  %last.i.sroa.71.1 = phi <4 x i32> [ %29, %if.then.i.us.23 ], [ %last.i.sroa.71.2, %if.end.i.us.22 ]
  %add17.i.us.24 = or disjoint i32 %add.i.us, 3072
  %cmp18.i.us.24 = icmp ult i32 %add17.i.us.24, %per_cta
  br i1 %cmp18.i.us.24, label %if.then.i.us.24, label %if.end.i.us.24

if.then.i.us.24:                                  ; preds = %if.end.i.us.23
  %add19.i.us.24 = add i32 %add17.i.us.24, %mul.i
  %idxprom20.i.us.24 = zext i32 %add19.i.us.24 to i64
  %arrayidx21.i.us.24 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.24
  %30 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.24, align 16, !tbaa !27
  br label %if.end.i.us.24

if.end.i.us.24:                                   ; preds = %if.then.i.us.24, %if.end.i.us.23
  %last.i.sroa.74.1 = phi <4 x i32> [ %30, %if.then.i.us.24 ], [ %last.i.sroa.74.2, %if.end.i.us.23 ]
  %add17.i.us.25 = add i32 %add.i.us, 3200
  %cmp18.i.us.25 = icmp ult i32 %add17.i.us.25, %per_cta
  br i1 %cmp18.i.us.25, label %if.then.i.us.25, label %if.end.i.us.25

if.then.i.us.25:                                  ; preds = %if.end.i.us.24
  %add19.i.us.25 = add i32 %add17.i.us.25, %mul.i
  %idxprom20.i.us.25 = zext i32 %add19.i.us.25 to i64
  %arrayidx21.i.us.25 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.25
  %31 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.25, align 16, !tbaa !27
  br label %if.end.i.us.25

if.end.i.us.25:                                   ; preds = %if.then.i.us.25, %if.end.i.us.24
  %last.i.sroa.77.1 = phi <4 x i32> [ %31, %if.then.i.us.25 ], [ %last.i.sroa.77.2, %if.end.i.us.24 ]
  %add17.i.us.26 = add i32 %add.i.us, 3328
  %cmp18.i.us.26 = icmp ult i32 %add17.i.us.26, %per_cta
  br i1 %cmp18.i.us.26, label %if.then.i.us.26, label %if.end.i.us.26

if.then.i.us.26:                                  ; preds = %if.end.i.us.25
  %add19.i.us.26 = add i32 %add17.i.us.26, %mul.i
  %idxprom20.i.us.26 = zext i32 %add19.i.us.26 to i64
  %arrayidx21.i.us.26 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.26
  %32 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.26, align 16, !tbaa !27
  br label %if.end.i.us.26

if.end.i.us.26:                                   ; preds = %if.then.i.us.26, %if.end.i.us.25
  %last.i.sroa.80.1 = phi <4 x i32> [ %32, %if.then.i.us.26 ], [ %last.i.sroa.80.2, %if.end.i.us.25 ]
  %add17.i.us.27 = add i32 %add.i.us, 3456
  %cmp18.i.us.27 = icmp ult i32 %add17.i.us.27, %per_cta
  br i1 %cmp18.i.us.27, label %if.then.i.us.27, label %if.end.i.us.27

if.then.i.us.27:                                  ; preds = %if.end.i.us.26
  %add19.i.us.27 = add i32 %add17.i.us.27, %mul.i
  %idxprom20.i.us.27 = zext i32 %add19.i.us.27 to i64
  %arrayidx21.i.us.27 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.27
  %33 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.27, align 16, !tbaa !27
  br label %if.end.i.us.27

if.end.i.us.27:                                   ; preds = %if.then.i.us.27, %if.end.i.us.26
  %last.i.sroa.83.1 = phi <4 x i32> [ %33, %if.then.i.us.27 ], [ %last.i.sroa.83.2, %if.end.i.us.26 ]
  %add17.i.us.28 = add i32 %add.i.us, 3584
  %cmp18.i.us.28 = icmp ult i32 %add17.i.us.28, %per_cta
  br i1 %cmp18.i.us.28, label %if.then.i.us.28, label %if.end.i.us.28

if.then.i.us.28:                                  ; preds = %if.end.i.us.27
  %add19.i.us.28 = add i32 %add17.i.us.28, %mul.i
  %idxprom20.i.us.28 = zext i32 %add19.i.us.28 to i64
  %arrayidx21.i.us.28 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.28
  %34 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.28, align 16, !tbaa !27
  br label %if.end.i.us.28

if.end.i.us.28:                                   ; preds = %if.then.i.us.28, %if.end.i.us.27
  %last.i.sroa.86.1 = phi <4 x i32> [ %34, %if.then.i.us.28 ], [ %last.i.sroa.86.2, %if.end.i.us.27 ]
  %add17.i.us.29 = add i32 %add.i.us, 3712
  %cmp18.i.us.29 = icmp ult i32 %add17.i.us.29, %per_cta
  br i1 %cmp18.i.us.29, label %if.then.i.us.29, label %if.end.i.us.29

if.then.i.us.29:                                  ; preds = %if.end.i.us.28
  %add19.i.us.29 = add i32 %add17.i.us.29, %mul.i
  %idxprom20.i.us.29 = zext i32 %add19.i.us.29 to i64
  %arrayidx21.i.us.29 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.29
  %35 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.29, align 16, !tbaa !27
  br label %if.end.i.us.29

if.end.i.us.29:                                   ; preds = %if.then.i.us.29, %if.end.i.us.28
  %last.i.sroa.89.1 = phi <4 x i32> [ %35, %if.then.i.us.29 ], [ %last.i.sroa.89.2, %if.end.i.us.28 ]
  %add17.i.us.30 = add i32 %add.i.us, 3840
  %cmp18.i.us.30 = icmp ult i32 %add17.i.us.30, %per_cta
  br i1 %cmp18.i.us.30, label %if.then.i.us.30, label %if.end.i.us.30

if.then.i.us.30:                                  ; preds = %if.end.i.us.29
  %add19.i.us.30 = add i32 %add17.i.us.30, %mul.i
  %idxprom20.i.us.30 = zext i32 %add19.i.us.30 to i64
  %arrayidx21.i.us.30 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.30
  %36 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.30, align 16, !tbaa !27
  br label %if.end.i.us.30

if.end.i.us.30:                                   ; preds = %if.then.i.us.30, %if.end.i.us.29
  %last.i.sroa.92.1 = phi <4 x i32> [ %36, %if.then.i.us.30 ], [ %last.i.sroa.92.2, %if.end.i.us.29 ]
  %add17.i.us.31 = add i32 %add.i.us, 3968
  %cmp18.i.us.31 = icmp ult i32 %add17.i.us.31, %per_cta
  br i1 %cmp18.i.us.31, label %if.then.i.us.31, label %if.end.i.us.31

if.then.i.us.31:                                  ; preds = %if.end.i.us.30
  %add19.i.us.31 = add i32 %add17.i.us.31, %mul.i
  %idxprom20.i.us.31 = zext i32 %add19.i.us.31 to i64
  %arrayidx21.i.us.31 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.31
  %37 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.31, align 16, !tbaa !27
  br label %if.end.i.us.31

if.end.i.us.31:                                   ; preds = %if.then.i.us.31, %if.end.i.us.30
  %last.i.sroa.95.1 = phi <4 x i32> [ %37, %if.then.i.us.31 ], [ %last.i.sroa.95.2, %if.end.i.us.30 ]
  %add28.i.us = add i32 %base.0.i49.us, 4096
  %cmp7.i.us = icmp ult i32 %add28.i.us, %per_cta
  br i1 %cmp7.i.us, label %for.cond11.i.preheader.us, label %for.cond6.i.for.cond.cleanup8.i_crit_edge.us, !llvm.loop !39

for.cond11.i.preheader.us:                        ; preds = %for.cond6.i.preheader.us, %if.end.i.us.31
  %last.i.sroa.95.2 = phi <4 x i32> [ %last.i.sroa.95.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.95.1, %if.end.i.us.31 ]
  %last.i.sroa.92.2 = phi <4 x i32> [ %last.i.sroa.92.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.92.1, %if.end.i.us.31 ]
  %last.i.sroa.89.2 = phi <4 x i32> [ %last.i.sroa.89.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.89.1, %if.end.i.us.31 ]
  %last.i.sroa.86.2 = phi <4 x i32> [ %last.i.sroa.86.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.86.1, %if.end.i.us.31 ]
  %last.i.sroa.83.2 = phi <4 x i32> [ %last.i.sroa.83.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.83.1, %if.end.i.us.31 ]
  %last.i.sroa.80.2 = phi <4 x i32> [ %last.i.sroa.80.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.80.1, %if.end.i.us.31 ]
  %last.i.sroa.77.2 = phi <4 x i32> [ %last.i.sroa.77.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.77.1, %if.end.i.us.31 ]
  %last.i.sroa.74.2 = phi <4 x i32> [ %last.i.sroa.74.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.74.1, %if.end.i.us.31 ]
  %last.i.sroa.71.2 = phi <4 x i32> [ %last.i.sroa.71.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.71.1, %if.end.i.us.31 ]
  %last.i.sroa.68.2 = phi <4 x i32> [ %last.i.sroa.68.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.68.1, %if.end.i.us.31 ]
  %last.i.sroa.65.2 = phi <4 x i32> [ %last.i.sroa.65.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.65.1, %if.end.i.us.31 ]
  %last.i.sroa.62.2 = phi <4 x i32> [ %last.i.sroa.62.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.62.1, %if.end.i.us.31 ]
  %last.i.sroa.59.2 = phi <4 x i32> [ %last.i.sroa.59.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.59.1, %if.end.i.us.31 ]
  %last.i.sroa.56.2 = phi <4 x i32> [ %last.i.sroa.56.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.56.1, %if.end.i.us.31 ]
  %last.i.sroa.53.2 = phi <4 x i32> [ %last.i.sroa.53.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.53.1, %if.end.i.us.31 ]
  %last.i.sroa.50.2 = phi <4 x i32> [ %last.i.sroa.50.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.50.1, %if.end.i.us.31 ]
  %last.i.sroa.47.2 = phi <4 x i32> [ %last.i.sroa.47.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.47.1, %if.end.i.us.31 ]
  %last.i.sroa.44.2 = phi <4 x i32> [ %last.i.sroa.44.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.44.1, %if.end.i.us.31 ]
  %last.i.sroa.41.2 = phi <4 x i32> [ %last.i.sroa.41.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.41.1, %if.end.i.us.31 ]
  %last.i.sroa.38.2 = phi <4 x i32> [ %last.i.sroa.38.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.38.1, %if.end.i.us.31 ]
  %last.i.sroa.35.2 = phi <4 x i32> [ %last.i.sroa.35.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.35.1, %if.end.i.us.31 ]
  %last.i.sroa.32.2 = phi <4 x i32> [ %last.i.sroa.32.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.32.1, %if.end.i.us.31 ]
  %last.i.sroa.29.2 = phi <4 x i32> [ %last.i.sroa.29.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.29.1, %if.end.i.us.31 ]
  %last.i.sroa.26.2 = phi <4 x i32> [ %last.i.sroa.26.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.26.1, %if.end.i.us.31 ]
  %last.i.sroa.23.2 = phi <4 x i32> [ %last.i.sroa.23.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.23.1, %if.end.i.us.31 ]
  %last.i.sroa.20.2 = phi <4 x i32> [ %last.i.sroa.20.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.20.1, %if.end.i.us.31 ]
  %last.i.sroa.17.2 = phi <4 x i32> [ %last.i.sroa.17.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.17.1, %if.end.i.us.31 ]
  %last.i.sroa.14.2 = phi <4 x i32> [ %last.i.sroa.14.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.14.1, %if.end.i.us.31 ]
  %last.i.sroa.11.2 = phi <4 x i32> [ %last.i.sroa.11.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.11.1, %if.end.i.us.31 ]
  %last.i.sroa.8.2 = phi <4 x i32> [ %last.i.sroa.8.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.8.1, %if.end.i.us.31 ]
  %last.i.sroa.5.2 = phi <4 x i32> [ %last.i.sroa.5.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.5.1, %if.end.i.us.31 ]
  %last.i.sroa.0.2 = phi <4 x i32> [ %last.i.sroa.0.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.0.1, %if.end.i.us.31 ]
  %base.0.i49.us = phi i32 [ 0, %for.cond6.i.preheader.us ], [ %add28.i.us, %if.end.i.us.31 ]
  %add.i.us = or disjoint i32 %base.0.i49.us, %5
  %cmp18.i.us = icmp ult i32 %add.i.us, %per_cta
  br i1 %cmp18.i.us, label %if.then.i.us, label %if.end.i.us

for.cond6.i.for.cond.cleanup8.i_crit_edge.us:     ; preds = %if.end.i.us.31
  %inc31.i.us = add nuw i32 %r.0.i51.us, 1
  %exitcond.not = icmp eq i32 %inc31.i.us, %repeats
  br i1 %exitcond.not, label %for.cond34.i.preheader, label %for.cond6.i.preheader.us, !llvm.loop !40

for.cond34.i.preheader:                           ; preds = %for.cond6.i.for.cond.cleanup8.i_crit_edge.us, %for.cond6.i.preheader.lr.ph, %if.end10.for.cond34.i.preheader_crit_edge
  %.pre-phi = phi i32 [ %.pre, %if.end10.for.cond34.i.preheader_crit_edge ], [ %5, %for.cond6.i.preheader.lr.ph ], [ %5, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.95.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.95.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.92.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.92.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.89.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.89.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.86.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.86.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.83.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.83.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.80.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.80.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.77.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.77.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.74.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.74.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.71.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.71.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.68.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.68.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.65.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.65.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.62.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.62.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.59.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.59.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.56.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.56.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.53.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.53.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.50.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.50.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.47.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.47.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.44.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.44.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.41.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.41.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.38.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.38.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.35.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.35.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.32.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.32.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.29.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.29.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.26.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.26.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.23.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.23.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.20.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.20.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.17.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.17.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.14.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.14.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.11.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.11.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.8.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.8.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.5.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.5.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.0.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.0.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %xor.i.1 = xor <4 x i32> %last.i.sroa.5.3, %last.i.sroa.0.3
  %xor.i.2 = xor <4 x i32> %last.i.sroa.8.3, %xor.i.1
  %xor.i.3 = xor <4 x i32> %last.i.sroa.11.3, %xor.i.2
  %xor.i.4 = xor <4 x i32> %last.i.sroa.14.3, %xor.i.3
  %xor.i.5 = xor <4 x i32> %last.i.sroa.17.3, %xor.i.4
  %xor.i.6 = xor <4 x i32> %last.i.sroa.20.3, %xor.i.5
  %xor.i.7 = xor <4 x i32> %last.i.sroa.23.3, %xor.i.6
  %xor.i.8 = xor <4 x i32> %last.i.sroa.26.3, %xor.i.7
  %xor.i.9 = xor <4 x i32> %last.i.sroa.29.3, %xor.i.8
  %xor.i.10 = xor <4 x i32> %last.i.sroa.32.3, %xor.i.9
  %xor.i.11 = xor <4 x i32> %last.i.sroa.35.3, %xor.i.10
  %xor.i.12 = xor <4 x i32> %last.i.sroa.38.3, %xor.i.11
  %xor.i.13 = xor <4 x i32> %last.i.sroa.41.3, %xor.i.12
  %xor.i.14 = xor <4 x i32> %last.i.sroa.44.3, %xor.i.13
  %xor.i.15 = xor <4 x i32> %last.i.sroa.47.3, %xor.i.14
  %xor.i.16 = xor <4 x i32> %last.i.sroa.50.3, %xor.i.15
  %xor.i.17 = xor <4 x i32> %last.i.sroa.53.3, %xor.i.16
  %xor.i.18 = xor <4 x i32> %last.i.sroa.56.3, %xor.i.17
  %xor.i.19 = xor <4 x i32> %last.i.sroa.59.3, %xor.i.18
  %xor.i.20 = xor <4 x i32> %last.i.sroa.62.3, %xor.i.19
  %xor.i.21 = xor <4 x i32> %last.i.sroa.65.3, %xor.i.20
  %xor.i.22 = xor <4 x i32> %last.i.sroa.68.3, %xor.i.21
  %xor.i.23 = xor <4 x i32> %last.i.sroa.71.3, %xor.i.22
  %xor.i.24 = xor <4 x i32> %last.i.sroa.74.3, %xor.i.23
  %xor.i.25 = xor <4 x i32> %last.i.sroa.77.3, %xor.i.24
  %xor.i.26 = xor <4 x i32> %last.i.sroa.80.3, %xor.i.25
  %xor.i.27 = xor <4 x i32> %last.i.sroa.83.3, %xor.i.26
  %xor.i.28 = xor <4 x i32> %last.i.sroa.86.3, %xor.i.27
  %xor.i.29 = xor <4 x i32> %last.i.sroa.89.3, %xor.i.28
  %xor.i.30 = xor <4 x i32> %last.i.sroa.92.3, %xor.i.29
  %xor.i.31 = xor <4 x i32> %last.i.sroa.95.3, %xor.i.30
  %mul44.i = shl i32 %4, 7
  %add46.i = add i32 %mul44.i, %.pre-phi
  %idxprom47.i = zext i32 %add46.i to i64
  %arrayidx48.i = getelementptr inbounds <4 x i32>, ptr addrspace(1) %output.coerce, i64 %idxprom47.i
  store <4 x i32> %xor.i.31, ptr addrspace(1) %arrayidx48.i, align 16, !tbaa !27
  br i1 %cmp.not, label %if.end20, label %if.then12

if.then12:                                        ; preds = %for.cond34.i.preheader
  fence syncscope("block") release
  tail call void @llvm.mxc.barrier()
  fence syncscope("block") acquire
  %cmp14 = icmp eq i32 %.pre-phi, 0
  br i1 %cmp14, label %if.then15, label %if.end20

if.then15:                                        ; preds = %if.then12
  %add.ptr16 = getelementptr inbounds i8, ptr addrspace(1) %overlap.coerce, i64 12
  %38 = atomicrmw add ptr addrspace(1) %add.ptr16, i32 1 syncscope("device-one-as") monotonic, align 4, !argrelate !31
  %39 = atomicrmw sub ptr addrspace(1) %overlap.coerce, i32 1 syncscope("device-one-as") monotonic, align 4, !argrelate !31
  br label %if.end20

if.end20:                                         ; preds = %if.then12, %if.then15, %for.cond34.i.preheader
  ret void
}

; Function Attrs: mustprogress nofree norecurse nounwind memory(argmem: readwrite, inaccessiblemem: readwrite)
define protected metaxgpu_kernel void @_Z12prewarm_readILi256ELi4EEvPVKDv4_jPS0_j(ptr addrspace(1) noundef %input.coerce, ptr addrspace(1) nocapture noundef writeonly %output.coerce, i32 noundef %per_cta) local_unnamed_addr #9 comdat {
entry:
  %0 = tail call noundef range(i32 0, 2147483647) i32 @llvm.mxc.block.id.x(), !range !15
  %mul.i = mul i32 %0, %per_cta
  %cmp7.i5.not = icmp eq i32 %per_cta, 0
  %.pre = tail call noundef range(i32 0, 1024) i32 @llvm.mxc.thread.id.x(), !range !26
  br i1 %cmp7.i5.not, label %for.cond34.i.preheader, label %for.cond11.i.preheader

for.cond11.i.preheader:                           ; preds = %entry, %if.end.i.3
  %last.i.sroa.11.0 = phi <4 x i32> [ %last.i.sroa.11.2, %if.end.i.3 ], [ zeroinitializer, %entry ]
  %last.i.sroa.8.0 = phi <4 x i32> [ %last.i.sroa.8.2, %if.end.i.3 ], [ zeroinitializer, %entry ]
  %last.i.sroa.5.0 = phi <4 x i32> [ %last.i.sroa.5.2, %if.end.i.3 ], [ zeroinitializer, %entry ]
  %last.i.sroa.0.0 = phi <4 x i32> [ %last.i.sroa.0.2, %if.end.i.3 ], [ zeroinitializer, %entry ]
  %base.0.i6 = phi i32 [ %add28.i, %if.end.i.3 ], [ 0, %entry ]
  %add.i = or disjoint i32 %base.0.i6, %.pre
  %cmp18.i = icmp ult i32 %add.i, %per_cta
  br i1 %cmp18.i, label %if.then.i, label %if.end.i

for.cond34.i.preheader.loopexit:                  ; preds = %if.end.i.3
  %1 = xor <4 x i32> %last.i.sroa.5.2, %last.i.sroa.0.2
  %2 = xor <4 x i32> %last.i.sroa.8.2, %1
  %3 = xor <4 x i32> %last.i.sroa.11.2, %2
  br label %for.cond34.i.preheader

for.cond34.i.preheader:                           ; preds = %entry, %for.cond34.i.preheader.loopexit
  %xor.i.3 = phi <4 x i32> [ %3, %for.cond34.i.preheader.loopexit ], [ zeroinitializer, %entry ]
  %mul44.i = shl i32 %0, 8
  %add46.i = add i32 %mul44.i, %.pre
  %idxprom47.i = zext i32 %add46.i to i64
  %arrayidx48.i = getelementptr inbounds <4 x i32>, ptr addrspace(1) %output.coerce, i64 %idxprom47.i
  store <4 x i32> %xor.i.3, ptr addrspace(1) %arrayidx48.i, align 16, !tbaa !27
  ret void

if.then.i:                                        ; preds = %for.cond11.i.preheader
  %add19.i = add i32 %add.i, %mul.i
  %idxprom20.i = zext i32 %add19.i to i64
  %arrayidx21.i = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i
  %4 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i, align 16, !tbaa !27
  br label %if.end.i

if.end.i:                                         ; preds = %if.then.i, %for.cond11.i.preheader
  %last.i.sroa.0.2 = phi <4 x i32> [ %4, %if.then.i ], [ %last.i.sroa.0.0, %for.cond11.i.preheader ]
  %add17.i.1 = add i32 %add.i, 256
  %cmp18.i.1 = icmp ult i32 %add17.i.1, %per_cta
  br i1 %cmp18.i.1, label %if.then.i.1, label %if.end.i.1

if.then.i.1:                                      ; preds = %if.end.i
  %add19.i.1 = add i32 %add17.i.1, %mul.i
  %idxprom20.i.1 = zext i32 %add19.i.1 to i64
  %arrayidx21.i.1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.1
  %5 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.1, align 16, !tbaa !27
  br label %if.end.i.1

if.end.i.1:                                       ; preds = %if.then.i.1, %if.end.i
  %last.i.sroa.5.2 = phi <4 x i32> [ %5, %if.then.i.1 ], [ %last.i.sroa.5.0, %if.end.i ]
  %add17.i.2 = add i32 %add.i, 512
  %cmp18.i.2 = icmp ult i32 %add17.i.2, %per_cta
  br i1 %cmp18.i.2, label %if.then.i.2, label %if.end.i.2

if.then.i.2:                                      ; preds = %if.end.i.1
  %add19.i.2 = add i32 %add17.i.2, %mul.i
  %idxprom20.i.2 = zext i32 %add19.i.2 to i64
  %arrayidx21.i.2 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.2
  %6 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.2, align 16, !tbaa !27
  br label %if.end.i.2

if.end.i.2:                                       ; preds = %if.then.i.2, %if.end.i.1
  %last.i.sroa.8.2 = phi <4 x i32> [ %6, %if.then.i.2 ], [ %last.i.sroa.8.0, %if.end.i.1 ]
  %add17.i.3 = add i32 %add.i, 768
  %cmp18.i.3 = icmp ult i32 %add17.i.3, %per_cta
  br i1 %cmp18.i.3, label %if.then.i.3, label %if.end.i.3

if.then.i.3:                                      ; preds = %if.end.i.2
  %add19.i.3 = add i32 %add17.i.3, %mul.i
  %idxprom20.i.3 = zext i32 %add19.i.3 to i64
  %arrayidx21.i.3 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.3
  %7 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.3, align 16, !tbaa !27
  br label %if.end.i.3

if.end.i.3:                                       ; preds = %if.then.i.3, %if.end.i.2
  %last.i.sroa.11.2 = phi <4 x i32> [ %7, %if.then.i.3 ], [ %last.i.sroa.11.0, %if.end.i.2 ]
  %add28.i = add i32 %base.0.i6, 1024
  %cmp7.i = icmp ult i32 %add28.i, %per_cta
  br i1 %cmp7.i, label %for.cond11.i.preheader, label %for.cond34.i.preheader.loopexit, !llvm.loop !41
}

; Function Attrs: convergent mustprogress norecurse nounwind
define protected metaxgpu_kernel void @_Z12ceiling_readILi256ELi4EEvPVKDv4_jPS0_jjPj(ptr addrspace(1) noundef %input.coerce, ptr addrspace(1) nocapture noundef writeonly %output.coerce, i32 noundef %per_cta, i32 noundef %repeats, ptr addrspace(1) noundef %overlap.coerce) local_unnamed_addr #10 comdat {
entry:
  %cmp.not = icmp eq ptr addrspace(1) %overlap.coerce, null
  br i1 %cmp.not, label %if.end10, label %if.then

if.then:                                          ; preds = %entry
  %0 = tail call noundef range(i32 0, 1024) i32 @llvm.mxc.thread.id.x(), !range !26
  %cmp4 = icmp eq i32 %0, 0
  br i1 %cmp4, label %if.end.i27, label %if.end

if.end.i27:                                       ; preds = %if.then
  %1 = atomicrmw add ptr addrspace(1) %overlap.coerce, i32 1 syncscope("device-one-as") monotonic, align 4, !argrelate !31
  %add = add i32 %1, 1
  %add.ptr = getelementptr inbounds i8, ptr addrspace(1) %overlap.coerce, i64 4
  %2 = atomicrmw umax ptr addrspace(1) %add.ptr, i32 %add syncscope("device-one-as") monotonic, align 4, !argrelate !31
  %add.ptr8 = getelementptr inbounds i8, ptr addrspace(1) %overlap.coerce, i64 8
  %3 = atomicrmw add ptr addrspace(1) %add.ptr8, i32 1 syncscope("device-one-as") monotonic, align 4, !argrelate !31
  br label %if.end

if.end:                                           ; preds = %if.end.i27, %if.then
  fence syncscope("block") release
  tail call void @llvm.mxc.barrier()
  fence syncscope("block") acquire
  br label %if.end10

if.end10:                                         ; preds = %if.end, %entry
  %4 = tail call noundef range(i32 0, 2147483647) i32 @llvm.mxc.block.id.x(), !range !15
  %mul.i = mul i32 %4, %per_cta
  %cmp2.i50.not = icmp eq i32 %repeats, 0
  br i1 %cmp2.i50.not, label %for.cond34.i.preheader, label %for.cond6.i.preheader.lr.ph

for.cond6.i.preheader.lr.ph:                      ; preds = %if.end10
  %cmp7.i48.not = icmp eq i32 %per_cta, 0
  %5 = tail call range(i32 0, 1024) i32 @llvm.mxc.thread.id.x(), !range !26
  br i1 %cmp7.i48.not, label %for.cond34.i.preheader, label %for.cond6.i.preheader.us.preheader

for.cond6.i.preheader.us.preheader:               ; preds = %for.cond6.i.preheader.lr.ph
  %xtraiter = and i32 %repeats, 3
  %6 = icmp ult i32 %repeats, 4
  br i1 %6, label %for.cond34.i.preheader.loopexit.unr-lcssa, label %for.cond6.i.preheader.us.preheader.new

for.cond6.i.preheader.us.preheader.new:           ; preds = %for.cond6.i.preheader.us.preheader
  %unroll_iter = and i32 %repeats, -4
  br label %for.cond6.i.preheader.us

for.cond6.i.preheader.us:                         ; preds = %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.3, %for.cond6.i.preheader.us.preheader.new
  %last.i.sroa.11.0 = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader.new ], [ %last.i.sroa.11.1.3, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.3 ]
  %last.i.sroa.8.0 = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader.new ], [ %last.i.sroa.8.1.3, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.3 ]
  %last.i.sroa.5.0 = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader.new ], [ %last.i.sroa.5.1.3, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.3 ]
  %last.i.sroa.0.0 = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader.new ], [ %last.i.sroa.0.1.3, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.3 ]
  %niter = phi i32 [ 0, %for.cond6.i.preheader.us.preheader.new ], [ %niter.next.3, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.3 ]
  br label %for.cond11.i.preheader.us

if.then.i.us:                                     ; preds = %for.cond11.i.preheader.us
  %add19.i.us = add i32 %add.i.us, %mul.i
  %idxprom20.i.us = zext i32 %add19.i.us to i64
  %arrayidx21.i.us = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us
  %7 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us, align 16, !tbaa !27
  br label %if.end.i.us

if.end.i.us:                                      ; preds = %if.then.i.us, %for.cond11.i.preheader.us
  %last.i.sroa.0.1 = phi <4 x i32> [ %7, %if.then.i.us ], [ %last.i.sroa.0.2, %for.cond11.i.preheader.us ]
  %add17.i.us.1 = add i32 %add.i.us, 256
  %cmp18.i.us.1 = icmp ult i32 %add17.i.us.1, %per_cta
  br i1 %cmp18.i.us.1, label %if.then.i.us.1, label %if.end.i.us.1

if.then.i.us.1:                                   ; preds = %if.end.i.us
  %add19.i.us.1 = add i32 %add17.i.us.1, %mul.i
  %idxprom20.i.us.1 = zext i32 %add19.i.us.1 to i64
  %arrayidx21.i.us.1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.1
  %8 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.1, align 16, !tbaa !27
  br label %if.end.i.us.1

if.end.i.us.1:                                    ; preds = %if.then.i.us.1, %if.end.i.us
  %last.i.sroa.5.1 = phi <4 x i32> [ %8, %if.then.i.us.1 ], [ %last.i.sroa.5.2, %if.end.i.us ]
  %add17.i.us.2 = add i32 %add.i.us, 512
  %cmp18.i.us.2 = icmp ult i32 %add17.i.us.2, %per_cta
  br i1 %cmp18.i.us.2, label %if.then.i.us.2, label %if.end.i.us.2

if.then.i.us.2:                                   ; preds = %if.end.i.us.1
  %add19.i.us.2 = add i32 %add17.i.us.2, %mul.i
  %idxprom20.i.us.2 = zext i32 %add19.i.us.2 to i64
  %arrayidx21.i.us.2 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.2
  %9 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.2, align 16, !tbaa !27
  br label %if.end.i.us.2

if.end.i.us.2:                                    ; preds = %if.then.i.us.2, %if.end.i.us.1
  %last.i.sroa.8.1 = phi <4 x i32> [ %9, %if.then.i.us.2 ], [ %last.i.sroa.8.2, %if.end.i.us.1 ]
  %add17.i.us.3 = add i32 %add.i.us, 768
  %cmp18.i.us.3 = icmp ult i32 %add17.i.us.3, %per_cta
  br i1 %cmp18.i.us.3, label %if.then.i.us.3, label %if.end.i.us.3

if.then.i.us.3:                                   ; preds = %if.end.i.us.2
  %add19.i.us.3 = add i32 %add17.i.us.3, %mul.i
  %idxprom20.i.us.3 = zext i32 %add19.i.us.3 to i64
  %arrayidx21.i.us.3 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.3
  %10 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.3, align 16, !tbaa !27
  br label %if.end.i.us.3

if.end.i.us.3:                                    ; preds = %if.then.i.us.3, %if.end.i.us.2
  %last.i.sroa.11.1 = phi <4 x i32> [ %10, %if.then.i.us.3 ], [ %last.i.sroa.11.2, %if.end.i.us.2 ]
  %add28.i.us = add i32 %base.0.i49.us, 1024
  %cmp7.i.us = icmp ult i32 %add28.i.us, %per_cta
  br i1 %cmp7.i.us, label %for.cond11.i.preheader.us, label %for.cond11.i.preheader.us.1, !llvm.loop !41

for.cond11.i.preheader.us:                        ; preds = %for.cond6.i.preheader.us, %if.end.i.us.3
  %last.i.sroa.11.2 = phi <4 x i32> [ %last.i.sroa.11.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.11.1, %if.end.i.us.3 ]
  %last.i.sroa.8.2 = phi <4 x i32> [ %last.i.sroa.8.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.8.1, %if.end.i.us.3 ]
  %last.i.sroa.5.2 = phi <4 x i32> [ %last.i.sroa.5.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.5.1, %if.end.i.us.3 ]
  %last.i.sroa.0.2 = phi <4 x i32> [ %last.i.sroa.0.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.0.1, %if.end.i.us.3 ]
  %base.0.i49.us = phi i32 [ 0, %for.cond6.i.preheader.us ], [ %add28.i.us, %if.end.i.us.3 ]
  %add.i.us = or disjoint i32 %base.0.i49.us, %5
  %cmp18.i.us = icmp ult i32 %add.i.us, %per_cta
  br i1 %cmp18.i.us, label %if.then.i.us, label %if.end.i.us

for.cond11.i.preheader.us.1:                      ; preds = %if.end.i.us.3, %if.end.i.us.3.1
  %last.i.sroa.11.2.1 = phi <4 x i32> [ %last.i.sroa.11.1.1, %if.end.i.us.3.1 ], [ %last.i.sroa.11.1, %if.end.i.us.3 ]
  %last.i.sroa.8.2.1 = phi <4 x i32> [ %last.i.sroa.8.1.1, %if.end.i.us.3.1 ], [ %last.i.sroa.8.1, %if.end.i.us.3 ]
  %last.i.sroa.5.2.1 = phi <4 x i32> [ %last.i.sroa.5.1.1, %if.end.i.us.3.1 ], [ %last.i.sroa.5.1, %if.end.i.us.3 ]
  %last.i.sroa.0.2.1 = phi <4 x i32> [ %last.i.sroa.0.1.1, %if.end.i.us.3.1 ], [ %last.i.sroa.0.1, %if.end.i.us.3 ]
  %base.0.i49.us.1 = phi i32 [ %add28.i.us.1, %if.end.i.us.3.1 ], [ 0, %if.end.i.us.3 ]
  %add.i.us.1 = or disjoint i32 %base.0.i49.us.1, %5
  %cmp18.i.us.162 = icmp ult i32 %add.i.us.1, %per_cta
  br i1 %cmp18.i.us.162, label %if.then.i.us.166, label %if.end.i.us.167

if.then.i.us.166:                                 ; preds = %for.cond11.i.preheader.us.1
  %add19.i.us.163 = add i32 %add.i.us.1, %mul.i
  %idxprom20.i.us.164 = zext i32 %add19.i.us.163 to i64
  %arrayidx21.i.us.165 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.164
  %11 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.165, align 16, !tbaa !27
  br label %if.end.i.us.167

if.end.i.us.167:                                  ; preds = %if.then.i.us.166, %for.cond11.i.preheader.us.1
  %last.i.sroa.0.1.1 = phi <4 x i32> [ %11, %if.then.i.us.166 ], [ %last.i.sroa.0.2.1, %for.cond11.i.preheader.us.1 ]
  %add17.i.us.1.1 = add i32 %add.i.us.1, 256
  %cmp18.i.us.1.1 = icmp ult i32 %add17.i.us.1.1, %per_cta
  br i1 %cmp18.i.us.1.1, label %if.then.i.us.1.1, label %if.end.i.us.1.1

if.then.i.us.1.1:                                 ; preds = %if.end.i.us.167
  %add19.i.us.1.1 = add i32 %add17.i.us.1.1, %mul.i
  %idxprom20.i.us.1.1 = zext i32 %add19.i.us.1.1 to i64
  %arrayidx21.i.us.1.1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.1.1
  %12 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.1.1, align 16, !tbaa !27
  br label %if.end.i.us.1.1

if.end.i.us.1.1:                                  ; preds = %if.then.i.us.1.1, %if.end.i.us.167
  %last.i.sroa.5.1.1 = phi <4 x i32> [ %12, %if.then.i.us.1.1 ], [ %last.i.sroa.5.2.1, %if.end.i.us.167 ]
  %add17.i.us.2.1 = add i32 %add.i.us.1, 512
  %cmp18.i.us.2.1 = icmp ult i32 %add17.i.us.2.1, %per_cta
  br i1 %cmp18.i.us.2.1, label %if.then.i.us.2.1, label %if.end.i.us.2.1

if.then.i.us.2.1:                                 ; preds = %if.end.i.us.1.1
  %add19.i.us.2.1 = add i32 %add17.i.us.2.1, %mul.i
  %idxprom20.i.us.2.1 = zext i32 %add19.i.us.2.1 to i64
  %arrayidx21.i.us.2.1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.2.1
  %13 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.2.1, align 16, !tbaa !27
  br label %if.end.i.us.2.1

if.end.i.us.2.1:                                  ; preds = %if.then.i.us.2.1, %if.end.i.us.1.1
  %last.i.sroa.8.1.1 = phi <4 x i32> [ %13, %if.then.i.us.2.1 ], [ %last.i.sroa.8.2.1, %if.end.i.us.1.1 ]
  %add17.i.us.3.1 = add i32 %add.i.us.1, 768
  %cmp18.i.us.3.1 = icmp ult i32 %add17.i.us.3.1, %per_cta
  br i1 %cmp18.i.us.3.1, label %if.then.i.us.3.1, label %if.end.i.us.3.1

if.then.i.us.3.1:                                 ; preds = %if.end.i.us.2.1
  %add19.i.us.3.1 = add i32 %add17.i.us.3.1, %mul.i
  %idxprom20.i.us.3.1 = zext i32 %add19.i.us.3.1 to i64
  %arrayidx21.i.us.3.1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.3.1
  %14 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.3.1, align 16, !tbaa !27
  br label %if.end.i.us.3.1

if.end.i.us.3.1:                                  ; preds = %if.then.i.us.3.1, %if.end.i.us.2.1
  %last.i.sroa.11.1.1 = phi <4 x i32> [ %14, %if.then.i.us.3.1 ], [ %last.i.sroa.11.2.1, %if.end.i.us.2.1 ]
  %add28.i.us.1 = add i32 %base.0.i49.us.1, 1024
  %cmp7.i.us.1 = icmp ult i32 %add28.i.us.1, %per_cta
  br i1 %cmp7.i.us.1, label %for.cond11.i.preheader.us.1, label %for.cond11.i.preheader.us.2, !llvm.loop !41

for.cond11.i.preheader.us.2:                      ; preds = %if.end.i.us.3.1, %if.end.i.us.3.2
  %last.i.sroa.11.2.2 = phi <4 x i32> [ %last.i.sroa.11.1.2, %if.end.i.us.3.2 ], [ %last.i.sroa.11.1.1, %if.end.i.us.3.1 ]
  %last.i.sroa.8.2.2 = phi <4 x i32> [ %last.i.sroa.8.1.2, %if.end.i.us.3.2 ], [ %last.i.sroa.8.1.1, %if.end.i.us.3.1 ]
  %last.i.sroa.5.2.2 = phi <4 x i32> [ %last.i.sroa.5.1.2, %if.end.i.us.3.2 ], [ %last.i.sroa.5.1.1, %if.end.i.us.3.1 ]
  %last.i.sroa.0.2.2 = phi <4 x i32> [ %last.i.sroa.0.1.2, %if.end.i.us.3.2 ], [ %last.i.sroa.0.1.1, %if.end.i.us.3.1 ]
  %base.0.i49.us.2 = phi i32 [ %add28.i.us.2, %if.end.i.us.3.2 ], [ 0, %if.end.i.us.3.1 ]
  %add.i.us.2 = or disjoint i32 %base.0.i49.us.2, %5
  %cmp18.i.us.268 = icmp ult i32 %add.i.us.2, %per_cta
  br i1 %cmp18.i.us.268, label %if.then.i.us.272, label %if.end.i.us.273

if.then.i.us.272:                                 ; preds = %for.cond11.i.preheader.us.2
  %add19.i.us.269 = add i32 %add.i.us.2, %mul.i
  %idxprom20.i.us.270 = zext i32 %add19.i.us.269 to i64
  %arrayidx21.i.us.271 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.270
  %15 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.271, align 16, !tbaa !27
  br label %if.end.i.us.273

if.end.i.us.273:                                  ; preds = %if.then.i.us.272, %for.cond11.i.preheader.us.2
  %last.i.sroa.0.1.2 = phi <4 x i32> [ %15, %if.then.i.us.272 ], [ %last.i.sroa.0.2.2, %for.cond11.i.preheader.us.2 ]
  %add17.i.us.1.2 = add i32 %add.i.us.2, 256
  %cmp18.i.us.1.2 = icmp ult i32 %add17.i.us.1.2, %per_cta
  br i1 %cmp18.i.us.1.2, label %if.then.i.us.1.2, label %if.end.i.us.1.2

if.then.i.us.1.2:                                 ; preds = %if.end.i.us.273
  %add19.i.us.1.2 = add i32 %add17.i.us.1.2, %mul.i
  %idxprom20.i.us.1.2 = zext i32 %add19.i.us.1.2 to i64
  %arrayidx21.i.us.1.2 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.1.2
  %16 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.1.2, align 16, !tbaa !27
  br label %if.end.i.us.1.2

if.end.i.us.1.2:                                  ; preds = %if.then.i.us.1.2, %if.end.i.us.273
  %last.i.sroa.5.1.2 = phi <4 x i32> [ %16, %if.then.i.us.1.2 ], [ %last.i.sroa.5.2.2, %if.end.i.us.273 ]
  %add17.i.us.2.2 = add i32 %add.i.us.2, 512
  %cmp18.i.us.2.2 = icmp ult i32 %add17.i.us.2.2, %per_cta
  br i1 %cmp18.i.us.2.2, label %if.then.i.us.2.2, label %if.end.i.us.2.2

if.then.i.us.2.2:                                 ; preds = %if.end.i.us.1.2
  %add19.i.us.2.2 = add i32 %add17.i.us.2.2, %mul.i
  %idxprom20.i.us.2.2 = zext i32 %add19.i.us.2.2 to i64
  %arrayidx21.i.us.2.2 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.2.2
  %17 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.2.2, align 16, !tbaa !27
  br label %if.end.i.us.2.2

if.end.i.us.2.2:                                  ; preds = %if.then.i.us.2.2, %if.end.i.us.1.2
  %last.i.sroa.8.1.2 = phi <4 x i32> [ %17, %if.then.i.us.2.2 ], [ %last.i.sroa.8.2.2, %if.end.i.us.1.2 ]
  %add17.i.us.3.2 = add i32 %add.i.us.2, 768
  %cmp18.i.us.3.2 = icmp ult i32 %add17.i.us.3.2, %per_cta
  br i1 %cmp18.i.us.3.2, label %if.then.i.us.3.2, label %if.end.i.us.3.2

if.then.i.us.3.2:                                 ; preds = %if.end.i.us.2.2
  %add19.i.us.3.2 = add i32 %add17.i.us.3.2, %mul.i
  %idxprom20.i.us.3.2 = zext i32 %add19.i.us.3.2 to i64
  %arrayidx21.i.us.3.2 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.3.2
  %18 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.3.2, align 16, !tbaa !27
  br label %if.end.i.us.3.2

if.end.i.us.3.2:                                  ; preds = %if.then.i.us.3.2, %if.end.i.us.2.2
  %last.i.sroa.11.1.2 = phi <4 x i32> [ %18, %if.then.i.us.3.2 ], [ %last.i.sroa.11.2.2, %if.end.i.us.2.2 ]
  %add28.i.us.2 = add i32 %base.0.i49.us.2, 1024
  %cmp7.i.us.2 = icmp ult i32 %add28.i.us.2, %per_cta
  br i1 %cmp7.i.us.2, label %for.cond11.i.preheader.us.2, label %for.cond11.i.preheader.us.3, !llvm.loop !41

for.cond11.i.preheader.us.3:                      ; preds = %if.end.i.us.3.2, %if.end.i.us.3.3
  %last.i.sroa.11.2.3 = phi <4 x i32> [ %last.i.sroa.11.1.3, %if.end.i.us.3.3 ], [ %last.i.sroa.11.1.2, %if.end.i.us.3.2 ]
  %last.i.sroa.8.2.3 = phi <4 x i32> [ %last.i.sroa.8.1.3, %if.end.i.us.3.3 ], [ %last.i.sroa.8.1.2, %if.end.i.us.3.2 ]
  %last.i.sroa.5.2.3 = phi <4 x i32> [ %last.i.sroa.5.1.3, %if.end.i.us.3.3 ], [ %last.i.sroa.5.1.2, %if.end.i.us.3.2 ]
  %last.i.sroa.0.2.3 = phi <4 x i32> [ %last.i.sroa.0.1.3, %if.end.i.us.3.3 ], [ %last.i.sroa.0.1.2, %if.end.i.us.3.2 ]
  %base.0.i49.us.3 = phi i32 [ %add28.i.us.3, %if.end.i.us.3.3 ], [ 0, %if.end.i.us.3.2 ]
  %add.i.us.3 = or disjoint i32 %base.0.i49.us.3, %5
  %cmp18.i.us.374 = icmp ult i32 %add.i.us.3, %per_cta
  br i1 %cmp18.i.us.374, label %if.then.i.us.378, label %if.end.i.us.379

if.then.i.us.378:                                 ; preds = %for.cond11.i.preheader.us.3
  %add19.i.us.375 = add i32 %add.i.us.3, %mul.i
  %idxprom20.i.us.376 = zext i32 %add19.i.us.375 to i64
  %arrayidx21.i.us.377 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.376
  %19 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.377, align 16, !tbaa !27
  br label %if.end.i.us.379

if.end.i.us.379:                                  ; preds = %if.then.i.us.378, %for.cond11.i.preheader.us.3
  %last.i.sroa.0.1.3 = phi <4 x i32> [ %19, %if.then.i.us.378 ], [ %last.i.sroa.0.2.3, %for.cond11.i.preheader.us.3 ]
  %add17.i.us.1.3 = add i32 %add.i.us.3, 256
  %cmp18.i.us.1.3 = icmp ult i32 %add17.i.us.1.3, %per_cta
  br i1 %cmp18.i.us.1.3, label %if.then.i.us.1.3, label %if.end.i.us.1.3

if.then.i.us.1.3:                                 ; preds = %if.end.i.us.379
  %add19.i.us.1.3 = add i32 %add17.i.us.1.3, %mul.i
  %idxprom20.i.us.1.3 = zext i32 %add19.i.us.1.3 to i64
  %arrayidx21.i.us.1.3 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.1.3
  %20 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.1.3, align 16, !tbaa !27
  br label %if.end.i.us.1.3

if.end.i.us.1.3:                                  ; preds = %if.then.i.us.1.3, %if.end.i.us.379
  %last.i.sroa.5.1.3 = phi <4 x i32> [ %20, %if.then.i.us.1.3 ], [ %last.i.sroa.5.2.3, %if.end.i.us.379 ]
  %add17.i.us.2.3 = add i32 %add.i.us.3, 512
  %cmp18.i.us.2.3 = icmp ult i32 %add17.i.us.2.3, %per_cta
  br i1 %cmp18.i.us.2.3, label %if.then.i.us.2.3, label %if.end.i.us.2.3

if.then.i.us.2.3:                                 ; preds = %if.end.i.us.1.3
  %add19.i.us.2.3 = add i32 %add17.i.us.2.3, %mul.i
  %idxprom20.i.us.2.3 = zext i32 %add19.i.us.2.3 to i64
  %arrayidx21.i.us.2.3 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.2.3
  %21 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.2.3, align 16, !tbaa !27
  br label %if.end.i.us.2.3

if.end.i.us.2.3:                                  ; preds = %if.then.i.us.2.3, %if.end.i.us.1.3
  %last.i.sroa.8.1.3 = phi <4 x i32> [ %21, %if.then.i.us.2.3 ], [ %last.i.sroa.8.2.3, %if.end.i.us.1.3 ]
  %add17.i.us.3.3 = add i32 %add.i.us.3, 768
  %cmp18.i.us.3.3 = icmp ult i32 %add17.i.us.3.3, %per_cta
  br i1 %cmp18.i.us.3.3, label %if.then.i.us.3.3, label %if.end.i.us.3.3

if.then.i.us.3.3:                                 ; preds = %if.end.i.us.2.3
  %add19.i.us.3.3 = add i32 %add17.i.us.3.3, %mul.i
  %idxprom20.i.us.3.3 = zext i32 %add19.i.us.3.3 to i64
  %arrayidx21.i.us.3.3 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.3.3
  %22 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.3.3, align 16, !tbaa !27
  br label %if.end.i.us.3.3

if.end.i.us.3.3:                                  ; preds = %if.then.i.us.3.3, %if.end.i.us.2.3
  %last.i.sroa.11.1.3 = phi <4 x i32> [ %22, %if.then.i.us.3.3 ], [ %last.i.sroa.11.2.3, %if.end.i.us.2.3 ]
  %add28.i.us.3 = add i32 %base.0.i49.us.3, 1024
  %cmp7.i.us.3 = icmp ult i32 %add28.i.us.3, %per_cta
  br i1 %cmp7.i.us.3, label %for.cond11.i.preheader.us.3, label %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.3, !llvm.loop !41

for.cond6.i.for.cond.cleanup8.i_crit_edge.us.3:   ; preds = %if.end.i.us.3.3
  %niter.next.3 = add i32 %niter, 4
  %niter.ncmp.3 = icmp eq i32 %niter.next.3, %unroll_iter
  br i1 %niter.ncmp.3, label %for.cond34.i.preheader.loopexit.unr-lcssa, label %for.cond6.i.preheader.us, !llvm.loop !42

for.cond34.i.preheader.loopexit.unr-lcssa:        ; preds = %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.3, %for.cond6.i.preheader.us.preheader
  %last.i.sroa.11.1.lcssa.lcssa.ph = phi <4 x i32> [ poison, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.11.1.3, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.3 ]
  %last.i.sroa.8.1.lcssa.lcssa.ph = phi <4 x i32> [ poison, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.8.1.3, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.3 ]
  %last.i.sroa.5.1.lcssa.lcssa.ph = phi <4 x i32> [ poison, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.5.1.3, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.3 ]
  %last.i.sroa.0.1.lcssa.lcssa.ph = phi <4 x i32> [ poison, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.0.1.3, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.3 ]
  %last.i.sroa.11.0.unr = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.11.1.3, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.3 ]
  %last.i.sroa.8.0.unr = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.8.1.3, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.3 ]
  %last.i.sroa.5.0.unr = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.5.1.3, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.3 ]
  %last.i.sroa.0.0.unr = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.0.1.3, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.3 ]
  %lcmp.mod.not = icmp eq i32 %xtraiter, 0
  br i1 %lcmp.mod.not, label %for.cond34.i.preheader, label %for.cond6.i.preheader.us.epil

for.cond6.i.preheader.us.epil:                    ; preds = %for.cond34.i.preheader.loopexit.unr-lcssa, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.epil
  %last.i.sroa.11.0.epil = phi <4 x i32> [ %last.i.sroa.11.1.epil, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.epil ], [ %last.i.sroa.11.0.unr, %for.cond34.i.preheader.loopexit.unr-lcssa ]
  %last.i.sroa.8.0.epil = phi <4 x i32> [ %last.i.sroa.8.1.epil, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.epil ], [ %last.i.sroa.8.0.unr, %for.cond34.i.preheader.loopexit.unr-lcssa ]
  %last.i.sroa.5.0.epil = phi <4 x i32> [ %last.i.sroa.5.1.epil, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.epil ], [ %last.i.sroa.5.0.unr, %for.cond34.i.preheader.loopexit.unr-lcssa ]
  %last.i.sroa.0.0.epil = phi <4 x i32> [ %last.i.sroa.0.1.epil, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.epil ], [ %last.i.sroa.0.0.unr, %for.cond34.i.preheader.loopexit.unr-lcssa ]
  %epil.iter = phi i32 [ %epil.iter.next, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.epil ], [ 0, %for.cond34.i.preheader.loopexit.unr-lcssa ]
  br label %for.cond11.i.preheader.us.epil

for.cond11.i.preheader.us.epil:                   ; preds = %if.end.i.us.3.epil, %for.cond6.i.preheader.us.epil
  %last.i.sroa.11.2.epil = phi <4 x i32> [ %last.i.sroa.11.0.epil, %for.cond6.i.preheader.us.epil ], [ %last.i.sroa.11.1.epil, %if.end.i.us.3.epil ]
  %last.i.sroa.8.2.epil = phi <4 x i32> [ %last.i.sroa.8.0.epil, %for.cond6.i.preheader.us.epil ], [ %last.i.sroa.8.1.epil, %if.end.i.us.3.epil ]
  %last.i.sroa.5.2.epil = phi <4 x i32> [ %last.i.sroa.5.0.epil, %for.cond6.i.preheader.us.epil ], [ %last.i.sroa.5.1.epil, %if.end.i.us.3.epil ]
  %last.i.sroa.0.2.epil = phi <4 x i32> [ %last.i.sroa.0.0.epil, %for.cond6.i.preheader.us.epil ], [ %last.i.sroa.0.1.epil, %if.end.i.us.3.epil ]
  %base.0.i49.us.epil = phi i32 [ 0, %for.cond6.i.preheader.us.epil ], [ %add28.i.us.epil, %if.end.i.us.3.epil ]
  %add.i.us.epil = or disjoint i32 %base.0.i49.us.epil, %5
  %cmp18.i.us.epil = icmp ult i32 %add.i.us.epil, %per_cta
  br i1 %cmp18.i.us.epil, label %if.then.i.us.epil, label %if.end.i.us.epil

if.then.i.us.epil:                                ; preds = %for.cond11.i.preheader.us.epil
  %add19.i.us.epil = add i32 %add.i.us.epil, %mul.i
  %idxprom20.i.us.epil = zext i32 %add19.i.us.epil to i64
  %arrayidx21.i.us.epil = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.epil
  %23 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.epil, align 16, !tbaa !27
  br label %if.end.i.us.epil

if.end.i.us.epil:                                 ; preds = %if.then.i.us.epil, %for.cond11.i.preheader.us.epil
  %last.i.sroa.0.1.epil = phi <4 x i32> [ %23, %if.then.i.us.epil ], [ %last.i.sroa.0.2.epil, %for.cond11.i.preheader.us.epil ]
  %add17.i.us.1.epil = add i32 %add.i.us.epil, 256
  %cmp18.i.us.1.epil = icmp ult i32 %add17.i.us.1.epil, %per_cta
  br i1 %cmp18.i.us.1.epil, label %if.then.i.us.1.epil, label %if.end.i.us.1.epil

if.then.i.us.1.epil:                              ; preds = %if.end.i.us.epil
  %add19.i.us.1.epil = add i32 %add17.i.us.1.epil, %mul.i
  %idxprom20.i.us.1.epil = zext i32 %add19.i.us.1.epil to i64
  %arrayidx21.i.us.1.epil = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.1.epil
  %24 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.1.epil, align 16, !tbaa !27
  br label %if.end.i.us.1.epil

if.end.i.us.1.epil:                               ; preds = %if.then.i.us.1.epil, %if.end.i.us.epil
  %last.i.sroa.5.1.epil = phi <4 x i32> [ %24, %if.then.i.us.1.epil ], [ %last.i.sroa.5.2.epil, %if.end.i.us.epil ]
  %add17.i.us.2.epil = add i32 %add.i.us.epil, 512
  %cmp18.i.us.2.epil = icmp ult i32 %add17.i.us.2.epil, %per_cta
  br i1 %cmp18.i.us.2.epil, label %if.then.i.us.2.epil, label %if.end.i.us.2.epil

if.then.i.us.2.epil:                              ; preds = %if.end.i.us.1.epil
  %add19.i.us.2.epil = add i32 %add17.i.us.2.epil, %mul.i
  %idxprom20.i.us.2.epil = zext i32 %add19.i.us.2.epil to i64
  %arrayidx21.i.us.2.epil = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.2.epil
  %25 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.2.epil, align 16, !tbaa !27
  br label %if.end.i.us.2.epil

if.end.i.us.2.epil:                               ; preds = %if.then.i.us.2.epil, %if.end.i.us.1.epil
  %last.i.sroa.8.1.epil = phi <4 x i32> [ %25, %if.then.i.us.2.epil ], [ %last.i.sroa.8.2.epil, %if.end.i.us.1.epil ]
  %add17.i.us.3.epil = add i32 %add.i.us.epil, 768
  %cmp18.i.us.3.epil = icmp ult i32 %add17.i.us.3.epil, %per_cta
  br i1 %cmp18.i.us.3.epil, label %if.then.i.us.3.epil, label %if.end.i.us.3.epil

if.then.i.us.3.epil:                              ; preds = %if.end.i.us.2.epil
  %add19.i.us.3.epil = add i32 %add17.i.us.3.epil, %mul.i
  %idxprom20.i.us.3.epil = zext i32 %add19.i.us.3.epil to i64
  %arrayidx21.i.us.3.epil = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.3.epil
  %26 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.3.epil, align 16, !tbaa !27
  br label %if.end.i.us.3.epil

if.end.i.us.3.epil:                               ; preds = %if.then.i.us.3.epil, %if.end.i.us.2.epil
  %last.i.sroa.11.1.epil = phi <4 x i32> [ %26, %if.then.i.us.3.epil ], [ %last.i.sroa.11.2.epil, %if.end.i.us.2.epil ]
  %add28.i.us.epil = add i32 %base.0.i49.us.epil, 1024
  %cmp7.i.us.epil = icmp ult i32 %add28.i.us.epil, %per_cta
  br i1 %cmp7.i.us.epil, label %for.cond11.i.preheader.us.epil, label %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.epil, !llvm.loop !41

for.cond6.i.for.cond.cleanup8.i_crit_edge.us.epil: ; preds = %if.end.i.us.3.epil
  %epil.iter.next = add i32 %epil.iter, 1
  %epil.iter.cmp.not = icmp eq i32 %epil.iter.next, %xtraiter
  br i1 %epil.iter.cmp.not, label %for.cond34.i.preheader, label %for.cond6.i.preheader.us.epil, !llvm.loop !43

for.cond34.i.preheader:                           ; preds = %for.cond34.i.preheader.loopexit.unr-lcssa, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.epil, %for.cond6.i.preheader.lr.ph, %if.end10
  %last.i.sroa.11.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.11.1.lcssa.lcssa.ph, %for.cond34.i.preheader.loopexit.unr-lcssa ], [ %last.i.sroa.11.1.epil, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.epil ]
  %last.i.sroa.8.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.8.1.lcssa.lcssa.ph, %for.cond34.i.preheader.loopexit.unr-lcssa ], [ %last.i.sroa.8.1.epil, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.epil ]
  %last.i.sroa.5.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.5.1.lcssa.lcssa.ph, %for.cond34.i.preheader.loopexit.unr-lcssa ], [ %last.i.sroa.5.1.epil, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.epil ]
  %last.i.sroa.0.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.0.1.lcssa.lcssa.ph, %for.cond34.i.preheader.loopexit.unr-lcssa ], [ %last.i.sroa.0.1.epil, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.epil ]
  %xor.i.1 = xor <4 x i32> %last.i.sroa.5.3, %last.i.sroa.0.3
  %xor.i.2 = xor <4 x i32> %last.i.sroa.8.3, %xor.i.1
  %xor.i.3 = xor <4 x i32> %last.i.sroa.11.3, %xor.i.2
  %mul44.i = shl i32 %4, 8
  %27 = tail call noundef range(i32 0, 1024) i32 @llvm.mxc.thread.id.x(), !range !26
  %add46.i = add i32 %mul44.i, %27
  %idxprom47.i = zext i32 %add46.i to i64
  %arrayidx48.i = getelementptr inbounds <4 x i32>, ptr addrspace(1) %output.coerce, i64 %idxprom47.i
  store <4 x i32> %xor.i.3, ptr addrspace(1) %arrayidx48.i, align 16, !tbaa !27
  br i1 %cmp.not, label %if.end20, label %if.then12

if.then12:                                        ; preds = %for.cond34.i.preheader
  fence syncscope("block") release
  tail call void @llvm.mxc.barrier()
  fence syncscope("block") acquire
  %cmp14 = icmp eq i32 %27, 0
  br i1 %cmp14, label %if.then15, label %if.end20

if.then15:                                        ; preds = %if.then12
  %add.ptr16 = getelementptr inbounds i8, ptr addrspace(1) %overlap.coerce, i64 12
  %28 = atomicrmw add ptr addrspace(1) %add.ptr16, i32 1 syncscope("device-one-as") monotonic, align 4, !argrelate !31
  %29 = atomicrmw sub ptr addrspace(1) %overlap.coerce, i32 1 syncscope("device-one-as") monotonic, align 4, !argrelate !31
  br label %if.end20

if.end20:                                         ; preds = %if.then12, %if.then15, %for.cond34.i.preheader
  ret void
}

; Function Attrs: mustprogress nofree norecurse nounwind memory(argmem: readwrite, inaccessiblemem: readwrite)
define protected metaxgpu_kernel void @_Z12prewarm_readILi256ELi8EEvPVKDv4_jPS0_j(ptr addrspace(1) noundef %input.coerce, ptr addrspace(1) nocapture noundef writeonly %output.coerce, i32 noundef %per_cta) local_unnamed_addr #9 comdat {
entry:
  %0 = tail call noundef range(i32 0, 2147483647) i32 @llvm.mxc.block.id.x(), !range !15
  %mul.i = mul i32 %0, %per_cta
  %cmp7.i5.not = icmp eq i32 %per_cta, 0
  %.pre = tail call noundef range(i32 0, 1024) i32 @llvm.mxc.thread.id.x(), !range !26
  br i1 %cmp7.i5.not, label %for.cond34.i.preheader, label %for.cond11.i.preheader

for.cond11.i.preheader:                           ; preds = %entry, %if.end.i.7
  %last.i.sroa.23.0 = phi <4 x i32> [ %last.i.sroa.23.2, %if.end.i.7 ], [ zeroinitializer, %entry ]
  %last.i.sroa.20.0 = phi <4 x i32> [ %last.i.sroa.20.2, %if.end.i.7 ], [ zeroinitializer, %entry ]
  %last.i.sroa.17.0 = phi <4 x i32> [ %last.i.sroa.17.2, %if.end.i.7 ], [ zeroinitializer, %entry ]
  %last.i.sroa.14.0 = phi <4 x i32> [ %last.i.sroa.14.2, %if.end.i.7 ], [ zeroinitializer, %entry ]
  %last.i.sroa.11.0 = phi <4 x i32> [ %last.i.sroa.11.2, %if.end.i.7 ], [ zeroinitializer, %entry ]
  %last.i.sroa.8.0 = phi <4 x i32> [ %last.i.sroa.8.2, %if.end.i.7 ], [ zeroinitializer, %entry ]
  %last.i.sroa.5.0 = phi <4 x i32> [ %last.i.sroa.5.2, %if.end.i.7 ], [ zeroinitializer, %entry ]
  %last.i.sroa.0.0 = phi <4 x i32> [ %last.i.sroa.0.2, %if.end.i.7 ], [ zeroinitializer, %entry ]
  %base.0.i6 = phi i32 [ %add28.i, %if.end.i.7 ], [ 0, %entry ]
  %add.i = or disjoint i32 %base.0.i6, %.pre
  %cmp18.i = icmp ult i32 %add.i, %per_cta
  br i1 %cmp18.i, label %if.then.i, label %if.end.i

for.cond34.i.preheader.loopexit:                  ; preds = %if.end.i.7
  %1 = xor <4 x i32> %last.i.sroa.5.2, %last.i.sroa.0.2
  %2 = xor <4 x i32> %last.i.sroa.8.2, %1
  %3 = xor <4 x i32> %last.i.sroa.11.2, %2
  %4 = xor <4 x i32> %last.i.sroa.14.2, %3
  %5 = xor <4 x i32> %last.i.sroa.17.2, %4
  %6 = xor <4 x i32> %last.i.sroa.20.2, %5
  %7 = xor <4 x i32> %last.i.sroa.23.2, %6
  br label %for.cond34.i.preheader

for.cond34.i.preheader:                           ; preds = %entry, %for.cond34.i.preheader.loopexit
  %xor.i.7 = phi <4 x i32> [ %7, %for.cond34.i.preheader.loopexit ], [ zeroinitializer, %entry ]
  %mul44.i = shl i32 %0, 8
  %add46.i = add i32 %mul44.i, %.pre
  %idxprom47.i = zext i32 %add46.i to i64
  %arrayidx48.i = getelementptr inbounds <4 x i32>, ptr addrspace(1) %output.coerce, i64 %idxprom47.i
  store <4 x i32> %xor.i.7, ptr addrspace(1) %arrayidx48.i, align 16, !tbaa !27
  ret void

if.then.i:                                        ; preds = %for.cond11.i.preheader
  %add19.i = add i32 %add.i, %mul.i
  %idxprom20.i = zext i32 %add19.i to i64
  %arrayidx21.i = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i
  %8 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i, align 16, !tbaa !27
  br label %if.end.i

if.end.i:                                         ; preds = %if.then.i, %for.cond11.i.preheader
  %last.i.sroa.0.2 = phi <4 x i32> [ %8, %if.then.i ], [ %last.i.sroa.0.0, %for.cond11.i.preheader ]
  %add17.i.1 = add nuw nsw i32 %add.i, 256
  %cmp18.i.1 = icmp ult i32 %add17.i.1, %per_cta
  br i1 %cmp18.i.1, label %if.then.i.1, label %if.end.i.1

if.then.i.1:                                      ; preds = %if.end.i
  %add19.i.1 = add i32 %add17.i.1, %mul.i
  %idxprom20.i.1 = zext i32 %add19.i.1 to i64
  %arrayidx21.i.1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.1
  %9 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.1, align 16, !tbaa !27
  br label %if.end.i.1

if.end.i.1:                                       ; preds = %if.then.i.1, %if.end.i
  %last.i.sroa.5.2 = phi <4 x i32> [ %9, %if.then.i.1 ], [ %last.i.sroa.5.0, %if.end.i ]
  %add17.i.2 = add nuw nsw i32 %add.i, 512
  %cmp18.i.2 = icmp ult i32 %add17.i.2, %per_cta
  br i1 %cmp18.i.2, label %if.then.i.2, label %if.end.i.2

if.then.i.2:                                      ; preds = %if.end.i.1
  %add19.i.2 = add i32 %add17.i.2, %mul.i
  %idxprom20.i.2 = zext i32 %add19.i.2 to i64
  %arrayidx21.i.2 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.2
  %10 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.2, align 16, !tbaa !27
  br label %if.end.i.2

if.end.i.2:                                       ; preds = %if.then.i.2, %if.end.i.1
  %last.i.sroa.8.2 = phi <4 x i32> [ %10, %if.then.i.2 ], [ %last.i.sroa.8.0, %if.end.i.1 ]
  %add17.i.3 = add nuw nsw i32 %add.i, 768
  %cmp18.i.3 = icmp ult i32 %add17.i.3, %per_cta
  br i1 %cmp18.i.3, label %if.then.i.3, label %if.end.i.3

if.then.i.3:                                      ; preds = %if.end.i.2
  %add19.i.3 = add i32 %add17.i.3, %mul.i
  %idxprom20.i.3 = zext i32 %add19.i.3 to i64
  %arrayidx21.i.3 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.3
  %11 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.3, align 16, !tbaa !27
  br label %if.end.i.3

if.end.i.3:                                       ; preds = %if.then.i.3, %if.end.i.2
  %last.i.sroa.11.2 = phi <4 x i32> [ %11, %if.then.i.3 ], [ %last.i.sroa.11.0, %if.end.i.2 ]
  %add17.i.4 = or disjoint i32 %add.i, 1024
  %cmp18.i.4 = icmp ult i32 %add17.i.4, %per_cta
  br i1 %cmp18.i.4, label %if.then.i.4, label %if.end.i.4

if.then.i.4:                                      ; preds = %if.end.i.3
  %add19.i.4 = add i32 %add17.i.4, %mul.i
  %idxprom20.i.4 = zext i32 %add19.i.4 to i64
  %arrayidx21.i.4 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.4
  %12 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.4, align 16, !tbaa !27
  br label %if.end.i.4

if.end.i.4:                                       ; preds = %if.then.i.4, %if.end.i.3
  %last.i.sroa.14.2 = phi <4 x i32> [ %12, %if.then.i.4 ], [ %last.i.sroa.14.0, %if.end.i.3 ]
  %add17.i.5 = add i32 %add.i, 1280
  %cmp18.i.5 = icmp ult i32 %add17.i.5, %per_cta
  br i1 %cmp18.i.5, label %if.then.i.5, label %if.end.i.5

if.then.i.5:                                      ; preds = %if.end.i.4
  %add19.i.5 = add i32 %add17.i.5, %mul.i
  %idxprom20.i.5 = zext i32 %add19.i.5 to i64
  %arrayidx21.i.5 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.5
  %13 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.5, align 16, !tbaa !27
  br label %if.end.i.5

if.end.i.5:                                       ; preds = %if.then.i.5, %if.end.i.4
  %last.i.sroa.17.2 = phi <4 x i32> [ %13, %if.then.i.5 ], [ %last.i.sroa.17.0, %if.end.i.4 ]
  %add17.i.6 = add i32 %add.i, 1536
  %cmp18.i.6 = icmp ult i32 %add17.i.6, %per_cta
  br i1 %cmp18.i.6, label %if.then.i.6, label %if.end.i.6

if.then.i.6:                                      ; preds = %if.end.i.5
  %add19.i.6 = add i32 %add17.i.6, %mul.i
  %idxprom20.i.6 = zext i32 %add19.i.6 to i64
  %arrayidx21.i.6 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.6
  %14 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.6, align 16, !tbaa !27
  br label %if.end.i.6

if.end.i.6:                                       ; preds = %if.then.i.6, %if.end.i.5
  %last.i.sroa.20.2 = phi <4 x i32> [ %14, %if.then.i.6 ], [ %last.i.sroa.20.0, %if.end.i.5 ]
  %add17.i.7 = add i32 %add.i, 1792
  %cmp18.i.7 = icmp ult i32 %add17.i.7, %per_cta
  br i1 %cmp18.i.7, label %if.then.i.7, label %if.end.i.7

if.then.i.7:                                      ; preds = %if.end.i.6
  %add19.i.7 = add i32 %add17.i.7, %mul.i
  %idxprom20.i.7 = zext i32 %add19.i.7 to i64
  %arrayidx21.i.7 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.7
  %15 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.7, align 16, !tbaa !27
  br label %if.end.i.7

if.end.i.7:                                       ; preds = %if.then.i.7, %if.end.i.6
  %last.i.sroa.23.2 = phi <4 x i32> [ %15, %if.then.i.7 ], [ %last.i.sroa.23.0, %if.end.i.6 ]
  %add28.i = add i32 %base.0.i6, 2048
  %cmp7.i = icmp ult i32 %add28.i, %per_cta
  br i1 %cmp7.i, label %for.cond11.i.preheader, label %for.cond34.i.preheader.loopexit, !llvm.loop !44
}

; Function Attrs: convergent mustprogress norecurse nounwind
define protected metaxgpu_kernel void @_Z12ceiling_readILi256ELi8EEvPVKDv4_jPS0_jjPj(ptr addrspace(1) noundef %input.coerce, ptr addrspace(1) nocapture noundef writeonly %output.coerce, i32 noundef %per_cta, i32 noundef %repeats, ptr addrspace(1) noundef %overlap.coerce) local_unnamed_addr #10 comdat {
entry:
  %cmp.not = icmp eq ptr addrspace(1) %overlap.coerce, null
  br i1 %cmp.not, label %if.end10, label %if.then

if.then:                                          ; preds = %entry
  %0 = tail call noundef range(i32 0, 1024) i32 @llvm.mxc.thread.id.x(), !range !26
  %cmp4 = icmp eq i32 %0, 0
  br i1 %cmp4, label %if.end.i27, label %if.end

if.end.i27:                                       ; preds = %if.then
  %1 = atomicrmw add ptr addrspace(1) %overlap.coerce, i32 1 syncscope("device-one-as") monotonic, align 4, !argrelate !31
  %add = add i32 %1, 1
  %add.ptr = getelementptr inbounds i8, ptr addrspace(1) %overlap.coerce, i64 4
  %2 = atomicrmw umax ptr addrspace(1) %add.ptr, i32 %add syncscope("device-one-as") monotonic, align 4, !argrelate !31
  %add.ptr8 = getelementptr inbounds i8, ptr addrspace(1) %overlap.coerce, i64 8
  %3 = atomicrmw add ptr addrspace(1) %add.ptr8, i32 1 syncscope("device-one-as") monotonic, align 4, !argrelate !31
  br label %if.end

if.end:                                           ; preds = %if.end.i27, %if.then
  fence syncscope("block") release
  tail call void @llvm.mxc.barrier()
  fence syncscope("block") acquire
  br label %if.end10

if.end10:                                         ; preds = %if.end, %entry
  %4 = tail call noundef range(i32 0, 2147483647) i32 @llvm.mxc.block.id.x(), !range !15
  %mul.i = mul i32 %4, %per_cta
  %cmp2.i50.not = icmp eq i32 %repeats, 0
  br i1 %cmp2.i50.not, label %for.cond34.i.preheader, label %for.cond6.i.preheader.lr.ph

for.cond6.i.preheader.lr.ph:                      ; preds = %if.end10
  %cmp7.i48.not = icmp eq i32 %per_cta, 0
  %5 = tail call range(i32 0, 1024) i32 @llvm.mxc.thread.id.x(), !range !26
  br i1 %cmp7.i48.not, label %for.cond34.i.preheader, label %for.cond6.i.preheader.us.preheader

for.cond6.i.preheader.us.preheader:               ; preds = %for.cond6.i.preheader.lr.ph
  %xtraiter = and i32 %repeats, 1
  %6 = icmp eq i32 %repeats, 1
  br i1 %6, label %for.cond34.i.preheader.loopexit.unr-lcssa, label %for.cond6.i.preheader.us.preheader.new

for.cond6.i.preheader.us.preheader.new:           ; preds = %for.cond6.i.preheader.us.preheader
  %unroll_iter = and i32 %repeats, -2
  br label %for.cond6.i.preheader.us

for.cond6.i.preheader.us:                         ; preds = %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1, %for.cond6.i.preheader.us.preheader.new
  %last.i.sroa.23.0 = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader.new ], [ %last.i.sroa.23.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.20.0 = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader.new ], [ %last.i.sroa.20.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.17.0 = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader.new ], [ %last.i.sroa.17.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.14.0 = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader.new ], [ %last.i.sroa.14.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.11.0 = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader.new ], [ %last.i.sroa.11.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.8.0 = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader.new ], [ %last.i.sroa.8.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.5.0 = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader.new ], [ %last.i.sroa.5.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.0.0 = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader.new ], [ %last.i.sroa.0.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %niter = phi i32 [ 0, %for.cond6.i.preheader.us.preheader.new ], [ %niter.next.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  br label %for.cond11.i.preheader.us

if.then.i.us:                                     ; preds = %for.cond11.i.preheader.us
  %add19.i.us = add i32 %add.i.us, %mul.i
  %idxprom20.i.us = zext i32 %add19.i.us to i64
  %arrayidx21.i.us = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us
  %7 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us, align 16, !tbaa !27
  br label %if.end.i.us

if.end.i.us:                                      ; preds = %if.then.i.us, %for.cond11.i.preheader.us
  %last.i.sroa.0.1 = phi <4 x i32> [ %7, %if.then.i.us ], [ %last.i.sroa.0.2, %for.cond11.i.preheader.us ]
  %add17.i.us.1 = add nuw nsw i32 %add.i.us, 256
  %cmp18.i.us.1 = icmp ult i32 %add17.i.us.1, %per_cta
  br i1 %cmp18.i.us.1, label %if.then.i.us.1, label %if.end.i.us.1

if.then.i.us.1:                                   ; preds = %if.end.i.us
  %add19.i.us.1 = add i32 %add17.i.us.1, %mul.i
  %idxprom20.i.us.1 = zext i32 %add19.i.us.1 to i64
  %arrayidx21.i.us.1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.1
  %8 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.1, align 16, !tbaa !27
  br label %if.end.i.us.1

if.end.i.us.1:                                    ; preds = %if.then.i.us.1, %if.end.i.us
  %last.i.sroa.5.1 = phi <4 x i32> [ %8, %if.then.i.us.1 ], [ %last.i.sroa.5.2, %if.end.i.us ]
  %add17.i.us.2 = add nuw nsw i32 %add.i.us, 512
  %cmp18.i.us.2 = icmp ult i32 %add17.i.us.2, %per_cta
  br i1 %cmp18.i.us.2, label %if.then.i.us.2, label %if.end.i.us.2

if.then.i.us.2:                                   ; preds = %if.end.i.us.1
  %add19.i.us.2 = add i32 %add17.i.us.2, %mul.i
  %idxprom20.i.us.2 = zext i32 %add19.i.us.2 to i64
  %arrayidx21.i.us.2 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.2
  %9 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.2, align 16, !tbaa !27
  br label %if.end.i.us.2

if.end.i.us.2:                                    ; preds = %if.then.i.us.2, %if.end.i.us.1
  %last.i.sroa.8.1 = phi <4 x i32> [ %9, %if.then.i.us.2 ], [ %last.i.sroa.8.2, %if.end.i.us.1 ]
  %add17.i.us.3 = add nuw nsw i32 %add.i.us, 768
  %cmp18.i.us.3 = icmp ult i32 %add17.i.us.3, %per_cta
  br i1 %cmp18.i.us.3, label %if.then.i.us.3, label %if.end.i.us.3

if.then.i.us.3:                                   ; preds = %if.end.i.us.2
  %add19.i.us.3 = add i32 %add17.i.us.3, %mul.i
  %idxprom20.i.us.3 = zext i32 %add19.i.us.3 to i64
  %arrayidx21.i.us.3 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.3
  %10 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.3, align 16, !tbaa !27
  br label %if.end.i.us.3

if.end.i.us.3:                                    ; preds = %if.then.i.us.3, %if.end.i.us.2
  %last.i.sroa.11.1 = phi <4 x i32> [ %10, %if.then.i.us.3 ], [ %last.i.sroa.11.2, %if.end.i.us.2 ]
  %add17.i.us.4 = or disjoint i32 %add.i.us, 1024
  %cmp18.i.us.4 = icmp ult i32 %add17.i.us.4, %per_cta
  br i1 %cmp18.i.us.4, label %if.then.i.us.4, label %if.end.i.us.4

if.then.i.us.4:                                   ; preds = %if.end.i.us.3
  %add19.i.us.4 = add i32 %add17.i.us.4, %mul.i
  %idxprom20.i.us.4 = zext i32 %add19.i.us.4 to i64
  %arrayidx21.i.us.4 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.4
  %11 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.4, align 16, !tbaa !27
  br label %if.end.i.us.4

if.end.i.us.4:                                    ; preds = %if.then.i.us.4, %if.end.i.us.3
  %last.i.sroa.14.1 = phi <4 x i32> [ %11, %if.then.i.us.4 ], [ %last.i.sroa.14.2, %if.end.i.us.3 ]
  %add17.i.us.5 = add i32 %add.i.us, 1280
  %cmp18.i.us.5 = icmp ult i32 %add17.i.us.5, %per_cta
  br i1 %cmp18.i.us.5, label %if.then.i.us.5, label %if.end.i.us.5

if.then.i.us.5:                                   ; preds = %if.end.i.us.4
  %add19.i.us.5 = add i32 %add17.i.us.5, %mul.i
  %idxprom20.i.us.5 = zext i32 %add19.i.us.5 to i64
  %arrayidx21.i.us.5 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.5
  %12 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.5, align 16, !tbaa !27
  br label %if.end.i.us.5

if.end.i.us.5:                                    ; preds = %if.then.i.us.5, %if.end.i.us.4
  %last.i.sroa.17.1 = phi <4 x i32> [ %12, %if.then.i.us.5 ], [ %last.i.sroa.17.2, %if.end.i.us.4 ]
  %add17.i.us.6 = add i32 %add.i.us, 1536
  %cmp18.i.us.6 = icmp ult i32 %add17.i.us.6, %per_cta
  br i1 %cmp18.i.us.6, label %if.then.i.us.6, label %if.end.i.us.6

if.then.i.us.6:                                   ; preds = %if.end.i.us.5
  %add19.i.us.6 = add i32 %add17.i.us.6, %mul.i
  %idxprom20.i.us.6 = zext i32 %add19.i.us.6 to i64
  %arrayidx21.i.us.6 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.6
  %13 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.6, align 16, !tbaa !27
  br label %if.end.i.us.6

if.end.i.us.6:                                    ; preds = %if.then.i.us.6, %if.end.i.us.5
  %last.i.sroa.20.1 = phi <4 x i32> [ %13, %if.then.i.us.6 ], [ %last.i.sroa.20.2, %if.end.i.us.5 ]
  %add17.i.us.7 = add i32 %add.i.us, 1792
  %cmp18.i.us.7 = icmp ult i32 %add17.i.us.7, %per_cta
  br i1 %cmp18.i.us.7, label %if.then.i.us.7, label %if.end.i.us.7

if.then.i.us.7:                                   ; preds = %if.end.i.us.6
  %add19.i.us.7 = add i32 %add17.i.us.7, %mul.i
  %idxprom20.i.us.7 = zext i32 %add19.i.us.7 to i64
  %arrayidx21.i.us.7 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.7
  %14 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.7, align 16, !tbaa !27
  br label %if.end.i.us.7

if.end.i.us.7:                                    ; preds = %if.then.i.us.7, %if.end.i.us.6
  %last.i.sroa.23.1 = phi <4 x i32> [ %14, %if.then.i.us.7 ], [ %last.i.sroa.23.2, %if.end.i.us.6 ]
  %add28.i.us = add i32 %base.0.i49.us, 2048
  %cmp7.i.us = icmp ult i32 %add28.i.us, %per_cta
  br i1 %cmp7.i.us, label %for.cond11.i.preheader.us, label %for.cond11.i.preheader.us.1, !llvm.loop !44

for.cond11.i.preheader.us:                        ; preds = %for.cond6.i.preheader.us, %if.end.i.us.7
  %last.i.sroa.23.2 = phi <4 x i32> [ %last.i.sroa.23.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.23.1, %if.end.i.us.7 ]
  %last.i.sroa.20.2 = phi <4 x i32> [ %last.i.sroa.20.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.20.1, %if.end.i.us.7 ]
  %last.i.sroa.17.2 = phi <4 x i32> [ %last.i.sroa.17.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.17.1, %if.end.i.us.7 ]
  %last.i.sroa.14.2 = phi <4 x i32> [ %last.i.sroa.14.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.14.1, %if.end.i.us.7 ]
  %last.i.sroa.11.2 = phi <4 x i32> [ %last.i.sroa.11.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.11.1, %if.end.i.us.7 ]
  %last.i.sroa.8.2 = phi <4 x i32> [ %last.i.sroa.8.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.8.1, %if.end.i.us.7 ]
  %last.i.sroa.5.2 = phi <4 x i32> [ %last.i.sroa.5.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.5.1, %if.end.i.us.7 ]
  %last.i.sroa.0.2 = phi <4 x i32> [ %last.i.sroa.0.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.0.1, %if.end.i.us.7 ]
  %base.0.i49.us = phi i32 [ 0, %for.cond6.i.preheader.us ], [ %add28.i.us, %if.end.i.us.7 ]
  %add.i.us = or disjoint i32 %base.0.i49.us, %5
  %cmp18.i.us = icmp ult i32 %add.i.us, %per_cta
  br i1 %cmp18.i.us, label %if.then.i.us, label %if.end.i.us

for.cond11.i.preheader.us.1:                      ; preds = %if.end.i.us.7, %if.end.i.us.7.1
  %last.i.sroa.23.2.1 = phi <4 x i32> [ %last.i.sroa.23.1.1, %if.end.i.us.7.1 ], [ %last.i.sroa.23.1, %if.end.i.us.7 ]
  %last.i.sroa.20.2.1 = phi <4 x i32> [ %last.i.sroa.20.1.1, %if.end.i.us.7.1 ], [ %last.i.sroa.20.1, %if.end.i.us.7 ]
  %last.i.sroa.17.2.1 = phi <4 x i32> [ %last.i.sroa.17.1.1, %if.end.i.us.7.1 ], [ %last.i.sroa.17.1, %if.end.i.us.7 ]
  %last.i.sroa.14.2.1 = phi <4 x i32> [ %last.i.sroa.14.1.1, %if.end.i.us.7.1 ], [ %last.i.sroa.14.1, %if.end.i.us.7 ]
  %last.i.sroa.11.2.1 = phi <4 x i32> [ %last.i.sroa.11.1.1, %if.end.i.us.7.1 ], [ %last.i.sroa.11.1, %if.end.i.us.7 ]
  %last.i.sroa.8.2.1 = phi <4 x i32> [ %last.i.sroa.8.1.1, %if.end.i.us.7.1 ], [ %last.i.sroa.8.1, %if.end.i.us.7 ]
  %last.i.sroa.5.2.1 = phi <4 x i32> [ %last.i.sroa.5.1.1, %if.end.i.us.7.1 ], [ %last.i.sroa.5.1, %if.end.i.us.7 ]
  %last.i.sroa.0.2.1 = phi <4 x i32> [ %last.i.sroa.0.1.1, %if.end.i.us.7.1 ], [ %last.i.sroa.0.1, %if.end.i.us.7 ]
  %base.0.i49.us.1 = phi i32 [ %add28.i.us.1, %if.end.i.us.7.1 ], [ 0, %if.end.i.us.7 ]
  %add.i.us.1 = or disjoint i32 %base.0.i49.us.1, %5
  %cmp18.i.us.166 = icmp ult i32 %add.i.us.1, %per_cta
  br i1 %cmp18.i.us.166, label %if.then.i.us.170, label %if.end.i.us.171

if.then.i.us.170:                                 ; preds = %for.cond11.i.preheader.us.1
  %add19.i.us.167 = add i32 %add.i.us.1, %mul.i
  %idxprom20.i.us.168 = zext i32 %add19.i.us.167 to i64
  %arrayidx21.i.us.169 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.168
  %15 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.169, align 16, !tbaa !27
  br label %if.end.i.us.171

if.end.i.us.171:                                  ; preds = %if.then.i.us.170, %for.cond11.i.preheader.us.1
  %last.i.sroa.0.1.1 = phi <4 x i32> [ %15, %if.then.i.us.170 ], [ %last.i.sroa.0.2.1, %for.cond11.i.preheader.us.1 ]
  %add17.i.us.1.1 = add nuw nsw i32 %add.i.us.1, 256
  %cmp18.i.us.1.1 = icmp ult i32 %add17.i.us.1.1, %per_cta
  br i1 %cmp18.i.us.1.1, label %if.then.i.us.1.1, label %if.end.i.us.1.1

if.then.i.us.1.1:                                 ; preds = %if.end.i.us.171
  %add19.i.us.1.1 = add i32 %add17.i.us.1.1, %mul.i
  %idxprom20.i.us.1.1 = zext i32 %add19.i.us.1.1 to i64
  %arrayidx21.i.us.1.1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.1.1
  %16 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.1.1, align 16, !tbaa !27
  br label %if.end.i.us.1.1

if.end.i.us.1.1:                                  ; preds = %if.then.i.us.1.1, %if.end.i.us.171
  %last.i.sroa.5.1.1 = phi <4 x i32> [ %16, %if.then.i.us.1.1 ], [ %last.i.sroa.5.2.1, %if.end.i.us.171 ]
  %add17.i.us.2.1 = add nuw nsw i32 %add.i.us.1, 512
  %cmp18.i.us.2.1 = icmp ult i32 %add17.i.us.2.1, %per_cta
  br i1 %cmp18.i.us.2.1, label %if.then.i.us.2.1, label %if.end.i.us.2.1

if.then.i.us.2.1:                                 ; preds = %if.end.i.us.1.1
  %add19.i.us.2.1 = add i32 %add17.i.us.2.1, %mul.i
  %idxprom20.i.us.2.1 = zext i32 %add19.i.us.2.1 to i64
  %arrayidx21.i.us.2.1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.2.1
  %17 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.2.1, align 16, !tbaa !27
  br label %if.end.i.us.2.1

if.end.i.us.2.1:                                  ; preds = %if.then.i.us.2.1, %if.end.i.us.1.1
  %last.i.sroa.8.1.1 = phi <4 x i32> [ %17, %if.then.i.us.2.1 ], [ %last.i.sroa.8.2.1, %if.end.i.us.1.1 ]
  %add17.i.us.3.1 = add nuw nsw i32 %add.i.us.1, 768
  %cmp18.i.us.3.1 = icmp ult i32 %add17.i.us.3.1, %per_cta
  br i1 %cmp18.i.us.3.1, label %if.then.i.us.3.1, label %if.end.i.us.3.1

if.then.i.us.3.1:                                 ; preds = %if.end.i.us.2.1
  %add19.i.us.3.1 = add i32 %add17.i.us.3.1, %mul.i
  %idxprom20.i.us.3.1 = zext i32 %add19.i.us.3.1 to i64
  %arrayidx21.i.us.3.1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.3.1
  %18 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.3.1, align 16, !tbaa !27
  br label %if.end.i.us.3.1

if.end.i.us.3.1:                                  ; preds = %if.then.i.us.3.1, %if.end.i.us.2.1
  %last.i.sroa.11.1.1 = phi <4 x i32> [ %18, %if.then.i.us.3.1 ], [ %last.i.sroa.11.2.1, %if.end.i.us.2.1 ]
  %add17.i.us.4.1 = or disjoint i32 %add.i.us.1, 1024
  %cmp18.i.us.4.1 = icmp ult i32 %add17.i.us.4.1, %per_cta
  br i1 %cmp18.i.us.4.1, label %if.then.i.us.4.1, label %if.end.i.us.4.1

if.then.i.us.4.1:                                 ; preds = %if.end.i.us.3.1
  %add19.i.us.4.1 = add i32 %add17.i.us.4.1, %mul.i
  %idxprom20.i.us.4.1 = zext i32 %add19.i.us.4.1 to i64
  %arrayidx21.i.us.4.1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.4.1
  %19 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.4.1, align 16, !tbaa !27
  br label %if.end.i.us.4.1

if.end.i.us.4.1:                                  ; preds = %if.then.i.us.4.1, %if.end.i.us.3.1
  %last.i.sroa.14.1.1 = phi <4 x i32> [ %19, %if.then.i.us.4.1 ], [ %last.i.sroa.14.2.1, %if.end.i.us.3.1 ]
  %add17.i.us.5.1 = add i32 %add.i.us.1, 1280
  %cmp18.i.us.5.1 = icmp ult i32 %add17.i.us.5.1, %per_cta
  br i1 %cmp18.i.us.5.1, label %if.then.i.us.5.1, label %if.end.i.us.5.1

if.then.i.us.5.1:                                 ; preds = %if.end.i.us.4.1
  %add19.i.us.5.1 = add i32 %add17.i.us.5.1, %mul.i
  %idxprom20.i.us.5.1 = zext i32 %add19.i.us.5.1 to i64
  %arrayidx21.i.us.5.1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.5.1
  %20 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.5.1, align 16, !tbaa !27
  br label %if.end.i.us.5.1

if.end.i.us.5.1:                                  ; preds = %if.then.i.us.5.1, %if.end.i.us.4.1
  %last.i.sroa.17.1.1 = phi <4 x i32> [ %20, %if.then.i.us.5.1 ], [ %last.i.sroa.17.2.1, %if.end.i.us.4.1 ]
  %add17.i.us.6.1 = add i32 %add.i.us.1, 1536
  %cmp18.i.us.6.1 = icmp ult i32 %add17.i.us.6.1, %per_cta
  br i1 %cmp18.i.us.6.1, label %if.then.i.us.6.1, label %if.end.i.us.6.1

if.then.i.us.6.1:                                 ; preds = %if.end.i.us.5.1
  %add19.i.us.6.1 = add i32 %add17.i.us.6.1, %mul.i
  %idxprom20.i.us.6.1 = zext i32 %add19.i.us.6.1 to i64
  %arrayidx21.i.us.6.1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.6.1
  %21 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.6.1, align 16, !tbaa !27
  br label %if.end.i.us.6.1

if.end.i.us.6.1:                                  ; preds = %if.then.i.us.6.1, %if.end.i.us.5.1
  %last.i.sroa.20.1.1 = phi <4 x i32> [ %21, %if.then.i.us.6.1 ], [ %last.i.sroa.20.2.1, %if.end.i.us.5.1 ]
  %add17.i.us.7.1 = add i32 %add.i.us.1, 1792
  %cmp18.i.us.7.1 = icmp ult i32 %add17.i.us.7.1, %per_cta
  br i1 %cmp18.i.us.7.1, label %if.then.i.us.7.1, label %if.end.i.us.7.1

if.then.i.us.7.1:                                 ; preds = %if.end.i.us.6.1
  %add19.i.us.7.1 = add i32 %add17.i.us.7.1, %mul.i
  %idxprom20.i.us.7.1 = zext i32 %add19.i.us.7.1 to i64
  %arrayidx21.i.us.7.1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.7.1
  %22 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.7.1, align 16, !tbaa !27
  br label %if.end.i.us.7.1

if.end.i.us.7.1:                                  ; preds = %if.then.i.us.7.1, %if.end.i.us.6.1
  %last.i.sroa.23.1.1 = phi <4 x i32> [ %22, %if.then.i.us.7.1 ], [ %last.i.sroa.23.2.1, %if.end.i.us.6.1 ]
  %add28.i.us.1 = add i32 %base.0.i49.us.1, 2048
  %cmp7.i.us.1 = icmp ult i32 %add28.i.us.1, %per_cta
  br i1 %cmp7.i.us.1, label %for.cond11.i.preheader.us.1, label %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1, !llvm.loop !44

for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1:   ; preds = %if.end.i.us.7.1
  %niter.next.1 = add i32 %niter, 2
  %niter.ncmp.1 = icmp eq i32 %niter.next.1, %unroll_iter
  br i1 %niter.ncmp.1, label %for.cond34.i.preheader.loopexit.unr-lcssa, label %for.cond6.i.preheader.us, !llvm.loop !45

for.cond34.i.preheader.loopexit.unr-lcssa:        ; preds = %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1, %for.cond6.i.preheader.us.preheader
  %last.i.sroa.23.1.lcssa.lcssa.ph = phi <4 x i32> [ poison, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.23.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.20.1.lcssa.lcssa.ph = phi <4 x i32> [ poison, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.20.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.17.1.lcssa.lcssa.ph = phi <4 x i32> [ poison, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.17.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.14.1.lcssa.lcssa.ph = phi <4 x i32> [ poison, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.14.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.11.1.lcssa.lcssa.ph = phi <4 x i32> [ poison, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.11.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.8.1.lcssa.lcssa.ph = phi <4 x i32> [ poison, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.8.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.5.1.lcssa.lcssa.ph = phi <4 x i32> [ poison, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.5.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.0.1.lcssa.lcssa.ph = phi <4 x i32> [ poison, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.0.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.23.0.unr = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.23.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.20.0.unr = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.20.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.17.0.unr = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.17.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.14.0.unr = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.14.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.11.0.unr = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.11.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.8.0.unr = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.8.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.5.0.unr = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.5.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %last.i.sroa.0.0.unr = phi <4 x i32> [ zeroinitializer, %for.cond6.i.preheader.us.preheader ], [ %last.i.sroa.0.1.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us.1 ]
  %lcmp.mod.not = icmp eq i32 %xtraiter, 0
  br i1 %lcmp.mod.not, label %for.cond34.i.preheader, label %for.cond11.i.preheader.us.epil

for.cond11.i.preheader.us.epil:                   ; preds = %for.cond34.i.preheader.loopexit.unr-lcssa, %if.end.i.us.7.epil
  %last.i.sroa.23.2.epil = phi <4 x i32> [ %last.i.sroa.23.1.epil, %if.end.i.us.7.epil ], [ %last.i.sroa.23.0.unr, %for.cond34.i.preheader.loopexit.unr-lcssa ]
  %last.i.sroa.20.2.epil = phi <4 x i32> [ %last.i.sroa.20.1.epil, %if.end.i.us.7.epil ], [ %last.i.sroa.20.0.unr, %for.cond34.i.preheader.loopexit.unr-lcssa ]
  %last.i.sroa.17.2.epil = phi <4 x i32> [ %last.i.sroa.17.1.epil, %if.end.i.us.7.epil ], [ %last.i.sroa.17.0.unr, %for.cond34.i.preheader.loopexit.unr-lcssa ]
  %last.i.sroa.14.2.epil = phi <4 x i32> [ %last.i.sroa.14.1.epil, %if.end.i.us.7.epil ], [ %last.i.sroa.14.0.unr, %for.cond34.i.preheader.loopexit.unr-lcssa ]
  %last.i.sroa.11.2.epil = phi <4 x i32> [ %last.i.sroa.11.1.epil, %if.end.i.us.7.epil ], [ %last.i.sroa.11.0.unr, %for.cond34.i.preheader.loopexit.unr-lcssa ]
  %last.i.sroa.8.2.epil = phi <4 x i32> [ %last.i.sroa.8.1.epil, %if.end.i.us.7.epil ], [ %last.i.sroa.8.0.unr, %for.cond34.i.preheader.loopexit.unr-lcssa ]
  %last.i.sroa.5.2.epil = phi <4 x i32> [ %last.i.sroa.5.1.epil, %if.end.i.us.7.epil ], [ %last.i.sroa.5.0.unr, %for.cond34.i.preheader.loopexit.unr-lcssa ]
  %last.i.sroa.0.2.epil = phi <4 x i32> [ %last.i.sroa.0.1.epil, %if.end.i.us.7.epil ], [ %last.i.sroa.0.0.unr, %for.cond34.i.preheader.loopexit.unr-lcssa ]
  %base.0.i49.us.epil = phi i32 [ %add28.i.us.epil, %if.end.i.us.7.epil ], [ 0, %for.cond34.i.preheader.loopexit.unr-lcssa ]
  %add.i.us.epil = or disjoint i32 %base.0.i49.us.epil, %5
  %cmp18.i.us.epil = icmp ult i32 %add.i.us.epil, %per_cta
  br i1 %cmp18.i.us.epil, label %if.then.i.us.epil, label %if.end.i.us.epil

if.then.i.us.epil:                                ; preds = %for.cond11.i.preheader.us.epil
  %add19.i.us.epil = add i32 %add.i.us.epil, %mul.i
  %idxprom20.i.us.epil = zext i32 %add19.i.us.epil to i64
  %arrayidx21.i.us.epil = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.epil
  %23 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.epil, align 16, !tbaa !27
  br label %if.end.i.us.epil

if.end.i.us.epil:                                 ; preds = %if.then.i.us.epil, %for.cond11.i.preheader.us.epil
  %last.i.sroa.0.1.epil = phi <4 x i32> [ %23, %if.then.i.us.epil ], [ %last.i.sroa.0.2.epil, %for.cond11.i.preheader.us.epil ]
  %add17.i.us.1.epil = add nuw nsw i32 %add.i.us.epil, 256
  %cmp18.i.us.1.epil = icmp ult i32 %add17.i.us.1.epil, %per_cta
  br i1 %cmp18.i.us.1.epil, label %if.then.i.us.1.epil, label %if.end.i.us.1.epil

if.then.i.us.1.epil:                              ; preds = %if.end.i.us.epil
  %add19.i.us.1.epil = add i32 %add17.i.us.1.epil, %mul.i
  %idxprom20.i.us.1.epil = zext i32 %add19.i.us.1.epil to i64
  %arrayidx21.i.us.1.epil = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.1.epil
  %24 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.1.epil, align 16, !tbaa !27
  br label %if.end.i.us.1.epil

if.end.i.us.1.epil:                               ; preds = %if.then.i.us.1.epil, %if.end.i.us.epil
  %last.i.sroa.5.1.epil = phi <4 x i32> [ %24, %if.then.i.us.1.epil ], [ %last.i.sroa.5.2.epil, %if.end.i.us.epil ]
  %add17.i.us.2.epil = add nuw nsw i32 %add.i.us.epil, 512
  %cmp18.i.us.2.epil = icmp ult i32 %add17.i.us.2.epil, %per_cta
  br i1 %cmp18.i.us.2.epil, label %if.then.i.us.2.epil, label %if.end.i.us.2.epil

if.then.i.us.2.epil:                              ; preds = %if.end.i.us.1.epil
  %add19.i.us.2.epil = add i32 %add17.i.us.2.epil, %mul.i
  %idxprom20.i.us.2.epil = zext i32 %add19.i.us.2.epil to i64
  %arrayidx21.i.us.2.epil = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.2.epil
  %25 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.2.epil, align 16, !tbaa !27
  br label %if.end.i.us.2.epil

if.end.i.us.2.epil:                               ; preds = %if.then.i.us.2.epil, %if.end.i.us.1.epil
  %last.i.sroa.8.1.epil = phi <4 x i32> [ %25, %if.then.i.us.2.epil ], [ %last.i.sroa.8.2.epil, %if.end.i.us.1.epil ]
  %add17.i.us.3.epil = add nuw nsw i32 %add.i.us.epil, 768
  %cmp18.i.us.3.epil = icmp ult i32 %add17.i.us.3.epil, %per_cta
  br i1 %cmp18.i.us.3.epil, label %if.then.i.us.3.epil, label %if.end.i.us.3.epil

if.then.i.us.3.epil:                              ; preds = %if.end.i.us.2.epil
  %add19.i.us.3.epil = add i32 %add17.i.us.3.epil, %mul.i
  %idxprom20.i.us.3.epil = zext i32 %add19.i.us.3.epil to i64
  %arrayidx21.i.us.3.epil = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.3.epil
  %26 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.3.epil, align 16, !tbaa !27
  br label %if.end.i.us.3.epil

if.end.i.us.3.epil:                               ; preds = %if.then.i.us.3.epil, %if.end.i.us.2.epil
  %last.i.sroa.11.1.epil = phi <4 x i32> [ %26, %if.then.i.us.3.epil ], [ %last.i.sroa.11.2.epil, %if.end.i.us.2.epil ]
  %add17.i.us.4.epil = or disjoint i32 %add.i.us.epil, 1024
  %cmp18.i.us.4.epil = icmp ult i32 %add17.i.us.4.epil, %per_cta
  br i1 %cmp18.i.us.4.epil, label %if.then.i.us.4.epil, label %if.end.i.us.4.epil

if.then.i.us.4.epil:                              ; preds = %if.end.i.us.3.epil
  %add19.i.us.4.epil = add i32 %add17.i.us.4.epil, %mul.i
  %idxprom20.i.us.4.epil = zext i32 %add19.i.us.4.epil to i64
  %arrayidx21.i.us.4.epil = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.4.epil
  %27 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.4.epil, align 16, !tbaa !27
  br label %if.end.i.us.4.epil

if.end.i.us.4.epil:                               ; preds = %if.then.i.us.4.epil, %if.end.i.us.3.epil
  %last.i.sroa.14.1.epil = phi <4 x i32> [ %27, %if.then.i.us.4.epil ], [ %last.i.sroa.14.2.epil, %if.end.i.us.3.epil ]
  %add17.i.us.5.epil = add i32 %add.i.us.epil, 1280
  %cmp18.i.us.5.epil = icmp ult i32 %add17.i.us.5.epil, %per_cta
  br i1 %cmp18.i.us.5.epil, label %if.then.i.us.5.epil, label %if.end.i.us.5.epil

if.then.i.us.5.epil:                              ; preds = %if.end.i.us.4.epil
  %add19.i.us.5.epil = add i32 %add17.i.us.5.epil, %mul.i
  %idxprom20.i.us.5.epil = zext i32 %add19.i.us.5.epil to i64
  %arrayidx21.i.us.5.epil = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.5.epil
  %28 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.5.epil, align 16, !tbaa !27
  br label %if.end.i.us.5.epil

if.end.i.us.5.epil:                               ; preds = %if.then.i.us.5.epil, %if.end.i.us.4.epil
  %last.i.sroa.17.1.epil = phi <4 x i32> [ %28, %if.then.i.us.5.epil ], [ %last.i.sroa.17.2.epil, %if.end.i.us.4.epil ]
  %add17.i.us.6.epil = add i32 %add.i.us.epil, 1536
  %cmp18.i.us.6.epil = icmp ult i32 %add17.i.us.6.epil, %per_cta
  br i1 %cmp18.i.us.6.epil, label %if.then.i.us.6.epil, label %if.end.i.us.6.epil

if.then.i.us.6.epil:                              ; preds = %if.end.i.us.5.epil
  %add19.i.us.6.epil = add i32 %add17.i.us.6.epil, %mul.i
  %idxprom20.i.us.6.epil = zext i32 %add19.i.us.6.epil to i64
  %arrayidx21.i.us.6.epil = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.6.epil
  %29 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.6.epil, align 16, !tbaa !27
  br label %if.end.i.us.6.epil

if.end.i.us.6.epil:                               ; preds = %if.then.i.us.6.epil, %if.end.i.us.5.epil
  %last.i.sroa.20.1.epil = phi <4 x i32> [ %29, %if.then.i.us.6.epil ], [ %last.i.sroa.20.2.epil, %if.end.i.us.5.epil ]
  %add17.i.us.7.epil = add i32 %add.i.us.epil, 1792
  %cmp18.i.us.7.epil = icmp ult i32 %add17.i.us.7.epil, %per_cta
  br i1 %cmp18.i.us.7.epil, label %if.then.i.us.7.epil, label %if.end.i.us.7.epil

if.then.i.us.7.epil:                              ; preds = %if.end.i.us.6.epil
  %add19.i.us.7.epil = add i32 %add17.i.us.7.epil, %mul.i
  %idxprom20.i.us.7.epil = zext i32 %add19.i.us.7.epil to i64
  %arrayidx21.i.us.7.epil = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.7.epil
  %30 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.7.epil, align 16, !tbaa !27
  br label %if.end.i.us.7.epil

if.end.i.us.7.epil:                               ; preds = %if.then.i.us.7.epil, %if.end.i.us.6.epil
  %last.i.sroa.23.1.epil = phi <4 x i32> [ %30, %if.then.i.us.7.epil ], [ %last.i.sroa.23.2.epil, %if.end.i.us.6.epil ]
  %add28.i.us.epil = add i32 %base.0.i49.us.epil, 2048
  %cmp7.i.us.epil = icmp ult i32 %add28.i.us.epil, %per_cta
  br i1 %cmp7.i.us.epil, label %for.cond11.i.preheader.us.epil, label %for.cond34.i.preheader, !llvm.loop !44

for.cond34.i.preheader:                           ; preds = %for.cond34.i.preheader.loopexit.unr-lcssa, %if.end.i.us.7.epil, %for.cond6.i.preheader.lr.ph, %if.end10
  %last.i.sroa.23.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.23.1.lcssa.lcssa.ph, %for.cond34.i.preheader.loopexit.unr-lcssa ], [ %last.i.sroa.23.1.epil, %if.end.i.us.7.epil ]
  %last.i.sroa.20.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.20.1.lcssa.lcssa.ph, %for.cond34.i.preheader.loopexit.unr-lcssa ], [ %last.i.sroa.20.1.epil, %if.end.i.us.7.epil ]
  %last.i.sroa.17.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.17.1.lcssa.lcssa.ph, %for.cond34.i.preheader.loopexit.unr-lcssa ], [ %last.i.sroa.17.1.epil, %if.end.i.us.7.epil ]
  %last.i.sroa.14.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.14.1.lcssa.lcssa.ph, %for.cond34.i.preheader.loopexit.unr-lcssa ], [ %last.i.sroa.14.1.epil, %if.end.i.us.7.epil ]
  %last.i.sroa.11.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.11.1.lcssa.lcssa.ph, %for.cond34.i.preheader.loopexit.unr-lcssa ], [ %last.i.sroa.11.1.epil, %if.end.i.us.7.epil ]
  %last.i.sroa.8.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.8.1.lcssa.lcssa.ph, %for.cond34.i.preheader.loopexit.unr-lcssa ], [ %last.i.sroa.8.1.epil, %if.end.i.us.7.epil ]
  %last.i.sroa.5.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.5.1.lcssa.lcssa.ph, %for.cond34.i.preheader.loopexit.unr-lcssa ], [ %last.i.sroa.5.1.epil, %if.end.i.us.7.epil ]
  %last.i.sroa.0.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.0.1.lcssa.lcssa.ph, %for.cond34.i.preheader.loopexit.unr-lcssa ], [ %last.i.sroa.0.1.epil, %if.end.i.us.7.epil ]
  %xor.i.1 = xor <4 x i32> %last.i.sroa.5.3, %last.i.sroa.0.3
  %xor.i.2 = xor <4 x i32> %last.i.sroa.8.3, %xor.i.1
  %xor.i.3 = xor <4 x i32> %last.i.sroa.11.3, %xor.i.2
  %xor.i.4 = xor <4 x i32> %last.i.sroa.14.3, %xor.i.3
  %xor.i.5 = xor <4 x i32> %last.i.sroa.17.3, %xor.i.4
  %xor.i.6 = xor <4 x i32> %last.i.sroa.20.3, %xor.i.5
  %xor.i.7 = xor <4 x i32> %last.i.sroa.23.3, %xor.i.6
  %mul44.i = shl i32 %4, 8
  %31 = tail call noundef range(i32 0, 1024) i32 @llvm.mxc.thread.id.x(), !range !26
  %add46.i = add i32 %mul44.i, %31
  %idxprom47.i = zext i32 %add46.i to i64
  %arrayidx48.i = getelementptr inbounds <4 x i32>, ptr addrspace(1) %output.coerce, i64 %idxprom47.i
  store <4 x i32> %xor.i.7, ptr addrspace(1) %arrayidx48.i, align 16, !tbaa !27
  br i1 %cmp.not, label %if.end20, label %if.then12

if.then12:                                        ; preds = %for.cond34.i.preheader
  fence syncscope("block") release
  tail call void @llvm.mxc.barrier()
  fence syncscope("block") acquire
  %cmp14 = icmp eq i32 %31, 0
  br i1 %cmp14, label %if.then15, label %if.end20

if.then15:                                        ; preds = %if.then12
  %add.ptr16 = getelementptr inbounds i8, ptr addrspace(1) %overlap.coerce, i64 12
  %32 = atomicrmw add ptr addrspace(1) %add.ptr16, i32 1 syncscope("device-one-as") monotonic, align 4, !argrelate !31
  %33 = atomicrmw sub ptr addrspace(1) %overlap.coerce, i32 1 syncscope("device-one-as") monotonic, align 4, !argrelate !31
  br label %if.end20

if.end20:                                         ; preds = %if.then12, %if.then15, %for.cond34.i.preheader
  ret void
}

; Function Attrs: mustprogress nofree norecurse nounwind memory(argmem: readwrite, inaccessiblemem: readwrite)
define protected metaxgpu_kernel void @_Z12prewarm_readILi256ELi16EEvPVKDv4_jPS0_j(ptr addrspace(1) noundef %input.coerce, ptr addrspace(1) nocapture noundef writeonly %output.coerce, i32 noundef %per_cta) local_unnamed_addr #9 comdat {
entry:
  %0 = tail call noundef range(i32 0, 2147483647) i32 @llvm.mxc.block.id.x(), !range !15
  %mul.i = mul i32 %0, %per_cta
  %cmp7.i5.not = icmp eq i32 %per_cta, 0
  %.pre = tail call noundef range(i32 0, 1024) i32 @llvm.mxc.thread.id.x(), !range !26
  br i1 %cmp7.i5.not, label %for.cond34.i.preheader, label %for.cond11.i.preheader

for.cond11.i.preheader:                           ; preds = %entry, %if.end.i.15
  %last.i.sroa.47.0 = phi <4 x i32> [ %last.i.sroa.47.2, %if.end.i.15 ], [ zeroinitializer, %entry ]
  %last.i.sroa.44.0 = phi <4 x i32> [ %last.i.sroa.44.2, %if.end.i.15 ], [ zeroinitializer, %entry ]
  %last.i.sroa.41.0 = phi <4 x i32> [ %last.i.sroa.41.2, %if.end.i.15 ], [ zeroinitializer, %entry ]
  %last.i.sroa.38.0 = phi <4 x i32> [ %last.i.sroa.38.2, %if.end.i.15 ], [ zeroinitializer, %entry ]
  %last.i.sroa.35.0 = phi <4 x i32> [ %last.i.sroa.35.2, %if.end.i.15 ], [ zeroinitializer, %entry ]
  %last.i.sroa.32.0 = phi <4 x i32> [ %last.i.sroa.32.2, %if.end.i.15 ], [ zeroinitializer, %entry ]
  %last.i.sroa.29.0 = phi <4 x i32> [ %last.i.sroa.29.2, %if.end.i.15 ], [ zeroinitializer, %entry ]
  %last.i.sroa.26.0 = phi <4 x i32> [ %last.i.sroa.26.2, %if.end.i.15 ], [ zeroinitializer, %entry ]
  %last.i.sroa.23.0 = phi <4 x i32> [ %last.i.sroa.23.2, %if.end.i.15 ], [ zeroinitializer, %entry ]
  %last.i.sroa.20.0 = phi <4 x i32> [ %last.i.sroa.20.2, %if.end.i.15 ], [ zeroinitializer, %entry ]
  %last.i.sroa.17.0 = phi <4 x i32> [ %last.i.sroa.17.2, %if.end.i.15 ], [ zeroinitializer, %entry ]
  %last.i.sroa.14.0 = phi <4 x i32> [ %last.i.sroa.14.2, %if.end.i.15 ], [ zeroinitializer, %entry ]
  %last.i.sroa.11.0 = phi <4 x i32> [ %last.i.sroa.11.2, %if.end.i.15 ], [ zeroinitializer, %entry ]
  %last.i.sroa.8.0 = phi <4 x i32> [ %last.i.sroa.8.2, %if.end.i.15 ], [ zeroinitializer, %entry ]
  %last.i.sroa.5.0 = phi <4 x i32> [ %last.i.sroa.5.2, %if.end.i.15 ], [ zeroinitializer, %entry ]
  %last.i.sroa.0.0 = phi <4 x i32> [ %last.i.sroa.0.2, %if.end.i.15 ], [ zeroinitializer, %entry ]
  %base.0.i6 = phi i32 [ %add28.i, %if.end.i.15 ], [ 0, %entry ]
  %add.i = or disjoint i32 %base.0.i6, %.pre
  %cmp18.i = icmp ult i32 %add.i, %per_cta
  br i1 %cmp18.i, label %if.then.i, label %if.end.i

for.cond34.i.preheader.loopexit:                  ; preds = %if.end.i.15
  %1 = xor <4 x i32> %last.i.sroa.5.2, %last.i.sroa.0.2
  %2 = xor <4 x i32> %last.i.sroa.8.2, %1
  %3 = xor <4 x i32> %last.i.sroa.11.2, %2
  %4 = xor <4 x i32> %last.i.sroa.14.2, %3
  %5 = xor <4 x i32> %last.i.sroa.17.2, %4
  %6 = xor <4 x i32> %last.i.sroa.20.2, %5
  %7 = xor <4 x i32> %last.i.sroa.23.2, %6
  %8 = xor <4 x i32> %last.i.sroa.26.2, %7
  %9 = xor <4 x i32> %last.i.sroa.29.2, %8
  %10 = xor <4 x i32> %last.i.sroa.32.2, %9
  %11 = xor <4 x i32> %last.i.sroa.35.2, %10
  %12 = xor <4 x i32> %last.i.sroa.38.2, %11
  %13 = xor <4 x i32> %last.i.sroa.41.2, %12
  %14 = xor <4 x i32> %last.i.sroa.44.2, %13
  %15 = xor <4 x i32> %last.i.sroa.47.2, %14
  br label %for.cond34.i.preheader

for.cond34.i.preheader:                           ; preds = %entry, %for.cond34.i.preheader.loopexit
  %xor.i.15 = phi <4 x i32> [ %15, %for.cond34.i.preheader.loopexit ], [ zeroinitializer, %entry ]
  %mul44.i = shl i32 %0, 8
  %add46.i = add i32 %mul44.i, %.pre
  %idxprom47.i = zext i32 %add46.i to i64
  %arrayidx48.i = getelementptr inbounds <4 x i32>, ptr addrspace(1) %output.coerce, i64 %idxprom47.i
  store <4 x i32> %xor.i.15, ptr addrspace(1) %arrayidx48.i, align 16, !tbaa !27
  ret void

if.then.i:                                        ; preds = %for.cond11.i.preheader
  %add19.i = add i32 %add.i, %mul.i
  %idxprom20.i = zext i32 %add19.i to i64
  %arrayidx21.i = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i
  %16 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i, align 16, !tbaa !27
  br label %if.end.i

if.end.i:                                         ; preds = %if.then.i, %for.cond11.i.preheader
  %last.i.sroa.0.2 = phi <4 x i32> [ %16, %if.then.i ], [ %last.i.sroa.0.0, %for.cond11.i.preheader ]
  %add17.i.1 = add nuw nsw i32 %add.i, 256
  %cmp18.i.1 = icmp ult i32 %add17.i.1, %per_cta
  br i1 %cmp18.i.1, label %if.then.i.1, label %if.end.i.1

if.then.i.1:                                      ; preds = %if.end.i
  %add19.i.1 = add i32 %add17.i.1, %mul.i
  %idxprom20.i.1 = zext i32 %add19.i.1 to i64
  %arrayidx21.i.1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.1
  %17 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.1, align 16, !tbaa !27
  br label %if.end.i.1

if.end.i.1:                                       ; preds = %if.then.i.1, %if.end.i
  %last.i.sroa.5.2 = phi <4 x i32> [ %17, %if.then.i.1 ], [ %last.i.sroa.5.0, %if.end.i ]
  %add17.i.2 = add nuw nsw i32 %add.i, 512
  %cmp18.i.2 = icmp ult i32 %add17.i.2, %per_cta
  br i1 %cmp18.i.2, label %if.then.i.2, label %if.end.i.2

if.then.i.2:                                      ; preds = %if.end.i.1
  %add19.i.2 = add i32 %add17.i.2, %mul.i
  %idxprom20.i.2 = zext i32 %add19.i.2 to i64
  %arrayidx21.i.2 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.2
  %18 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.2, align 16, !tbaa !27
  br label %if.end.i.2

if.end.i.2:                                       ; preds = %if.then.i.2, %if.end.i.1
  %last.i.sroa.8.2 = phi <4 x i32> [ %18, %if.then.i.2 ], [ %last.i.sroa.8.0, %if.end.i.1 ]
  %add17.i.3 = add nuw nsw i32 %add.i, 768
  %cmp18.i.3 = icmp ult i32 %add17.i.3, %per_cta
  br i1 %cmp18.i.3, label %if.then.i.3, label %if.end.i.3

if.then.i.3:                                      ; preds = %if.end.i.2
  %add19.i.3 = add i32 %add17.i.3, %mul.i
  %idxprom20.i.3 = zext i32 %add19.i.3 to i64
  %arrayidx21.i.3 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.3
  %19 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.3, align 16, !tbaa !27
  br label %if.end.i.3

if.end.i.3:                                       ; preds = %if.then.i.3, %if.end.i.2
  %last.i.sroa.11.2 = phi <4 x i32> [ %19, %if.then.i.3 ], [ %last.i.sroa.11.0, %if.end.i.2 ]
  %add17.i.4 = or disjoint i32 %add.i, 1024
  %cmp18.i.4 = icmp ult i32 %add17.i.4, %per_cta
  br i1 %cmp18.i.4, label %if.then.i.4, label %if.end.i.4

if.then.i.4:                                      ; preds = %if.end.i.3
  %add19.i.4 = add i32 %add17.i.4, %mul.i
  %idxprom20.i.4 = zext i32 %add19.i.4 to i64
  %arrayidx21.i.4 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.4
  %20 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.4, align 16, !tbaa !27
  br label %if.end.i.4

if.end.i.4:                                       ; preds = %if.then.i.4, %if.end.i.3
  %last.i.sroa.14.2 = phi <4 x i32> [ %20, %if.then.i.4 ], [ %last.i.sroa.14.0, %if.end.i.3 ]
  %add17.i.5 = add nuw nsw i32 %add.i, 1280
  %cmp18.i.5 = icmp ult i32 %add17.i.5, %per_cta
  br i1 %cmp18.i.5, label %if.then.i.5, label %if.end.i.5

if.then.i.5:                                      ; preds = %if.end.i.4
  %add19.i.5 = add i32 %add17.i.5, %mul.i
  %idxprom20.i.5 = zext i32 %add19.i.5 to i64
  %arrayidx21.i.5 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.5
  %21 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.5, align 16, !tbaa !27
  br label %if.end.i.5

if.end.i.5:                                       ; preds = %if.then.i.5, %if.end.i.4
  %last.i.sroa.17.2 = phi <4 x i32> [ %21, %if.then.i.5 ], [ %last.i.sroa.17.0, %if.end.i.4 ]
  %add17.i.6 = add nuw nsw i32 %add.i, 1536
  %cmp18.i.6 = icmp ult i32 %add17.i.6, %per_cta
  br i1 %cmp18.i.6, label %if.then.i.6, label %if.end.i.6

if.then.i.6:                                      ; preds = %if.end.i.5
  %add19.i.6 = add i32 %add17.i.6, %mul.i
  %idxprom20.i.6 = zext i32 %add19.i.6 to i64
  %arrayidx21.i.6 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.6
  %22 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.6, align 16, !tbaa !27
  br label %if.end.i.6

if.end.i.6:                                       ; preds = %if.then.i.6, %if.end.i.5
  %last.i.sroa.20.2 = phi <4 x i32> [ %22, %if.then.i.6 ], [ %last.i.sroa.20.0, %if.end.i.5 ]
  %add17.i.7 = add nuw nsw i32 %add.i, 1792
  %cmp18.i.7 = icmp ult i32 %add17.i.7, %per_cta
  br i1 %cmp18.i.7, label %if.then.i.7, label %if.end.i.7

if.then.i.7:                                      ; preds = %if.end.i.6
  %add19.i.7 = add i32 %add17.i.7, %mul.i
  %idxprom20.i.7 = zext i32 %add19.i.7 to i64
  %arrayidx21.i.7 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.7
  %23 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.7, align 16, !tbaa !27
  br label %if.end.i.7

if.end.i.7:                                       ; preds = %if.then.i.7, %if.end.i.6
  %last.i.sroa.23.2 = phi <4 x i32> [ %23, %if.then.i.7 ], [ %last.i.sroa.23.0, %if.end.i.6 ]
  %add17.i.8 = or disjoint i32 %add.i, 2048
  %cmp18.i.8 = icmp ult i32 %add17.i.8, %per_cta
  br i1 %cmp18.i.8, label %if.then.i.8, label %if.end.i.8

if.then.i.8:                                      ; preds = %if.end.i.7
  %add19.i.8 = add i32 %add17.i.8, %mul.i
  %idxprom20.i.8 = zext i32 %add19.i.8 to i64
  %arrayidx21.i.8 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.8
  %24 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.8, align 16, !tbaa !27
  br label %if.end.i.8

if.end.i.8:                                       ; preds = %if.then.i.8, %if.end.i.7
  %last.i.sroa.26.2 = phi <4 x i32> [ %24, %if.then.i.8 ], [ %last.i.sroa.26.0, %if.end.i.7 ]
  %add17.i.9 = add nuw nsw i32 %add.i, 2304
  %cmp18.i.9 = icmp ult i32 %add17.i.9, %per_cta
  br i1 %cmp18.i.9, label %if.then.i.9, label %if.end.i.9

if.then.i.9:                                      ; preds = %if.end.i.8
  %add19.i.9 = add i32 %add17.i.9, %mul.i
  %idxprom20.i.9 = zext i32 %add19.i.9 to i64
  %arrayidx21.i.9 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.9
  %25 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.9, align 16, !tbaa !27
  br label %if.end.i.9

if.end.i.9:                                       ; preds = %if.then.i.9, %if.end.i.8
  %last.i.sroa.29.2 = phi <4 x i32> [ %25, %if.then.i.9 ], [ %last.i.sroa.29.0, %if.end.i.8 ]
  %add17.i.10 = add nuw nsw i32 %add.i, 2560
  %cmp18.i.10 = icmp ult i32 %add17.i.10, %per_cta
  br i1 %cmp18.i.10, label %if.then.i.10, label %if.end.i.10

if.then.i.10:                                     ; preds = %if.end.i.9
  %add19.i.10 = add i32 %add17.i.10, %mul.i
  %idxprom20.i.10 = zext i32 %add19.i.10 to i64
  %arrayidx21.i.10 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.10
  %26 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.10, align 16, !tbaa !27
  br label %if.end.i.10

if.end.i.10:                                      ; preds = %if.then.i.10, %if.end.i.9
  %last.i.sroa.32.2 = phi <4 x i32> [ %26, %if.then.i.10 ], [ %last.i.sroa.32.0, %if.end.i.9 ]
  %add17.i.11 = add nuw nsw i32 %add.i, 2816
  %cmp18.i.11 = icmp ult i32 %add17.i.11, %per_cta
  br i1 %cmp18.i.11, label %if.then.i.11, label %if.end.i.11

if.then.i.11:                                     ; preds = %if.end.i.10
  %add19.i.11 = add i32 %add17.i.11, %mul.i
  %idxprom20.i.11 = zext i32 %add19.i.11 to i64
  %arrayidx21.i.11 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.11
  %27 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.11, align 16, !tbaa !27
  br label %if.end.i.11

if.end.i.11:                                      ; preds = %if.then.i.11, %if.end.i.10
  %last.i.sroa.35.2 = phi <4 x i32> [ %27, %if.then.i.11 ], [ %last.i.sroa.35.0, %if.end.i.10 ]
  %add17.i.12 = or disjoint i32 %add.i, 3072
  %cmp18.i.12 = icmp ult i32 %add17.i.12, %per_cta
  br i1 %cmp18.i.12, label %if.then.i.12, label %if.end.i.12

if.then.i.12:                                     ; preds = %if.end.i.11
  %add19.i.12 = add i32 %add17.i.12, %mul.i
  %idxprom20.i.12 = zext i32 %add19.i.12 to i64
  %arrayidx21.i.12 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.12
  %28 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.12, align 16, !tbaa !27
  br label %if.end.i.12

if.end.i.12:                                      ; preds = %if.then.i.12, %if.end.i.11
  %last.i.sroa.38.2 = phi <4 x i32> [ %28, %if.then.i.12 ], [ %last.i.sroa.38.0, %if.end.i.11 ]
  %add17.i.13 = add i32 %add.i, 3328
  %cmp18.i.13 = icmp ult i32 %add17.i.13, %per_cta
  br i1 %cmp18.i.13, label %if.then.i.13, label %if.end.i.13

if.then.i.13:                                     ; preds = %if.end.i.12
  %add19.i.13 = add i32 %add17.i.13, %mul.i
  %idxprom20.i.13 = zext i32 %add19.i.13 to i64
  %arrayidx21.i.13 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.13
  %29 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.13, align 16, !tbaa !27
  br label %if.end.i.13

if.end.i.13:                                      ; preds = %if.then.i.13, %if.end.i.12
  %last.i.sroa.41.2 = phi <4 x i32> [ %29, %if.then.i.13 ], [ %last.i.sroa.41.0, %if.end.i.12 ]
  %add17.i.14 = add i32 %add.i, 3584
  %cmp18.i.14 = icmp ult i32 %add17.i.14, %per_cta
  br i1 %cmp18.i.14, label %if.then.i.14, label %if.end.i.14

if.then.i.14:                                     ; preds = %if.end.i.13
  %add19.i.14 = add i32 %add17.i.14, %mul.i
  %idxprom20.i.14 = zext i32 %add19.i.14 to i64
  %arrayidx21.i.14 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.14
  %30 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.14, align 16, !tbaa !27
  br label %if.end.i.14

if.end.i.14:                                      ; preds = %if.then.i.14, %if.end.i.13
  %last.i.sroa.44.2 = phi <4 x i32> [ %30, %if.then.i.14 ], [ %last.i.sroa.44.0, %if.end.i.13 ]
  %add17.i.15 = add i32 %add.i, 3840
  %cmp18.i.15 = icmp ult i32 %add17.i.15, %per_cta
  br i1 %cmp18.i.15, label %if.then.i.15, label %if.end.i.15

if.then.i.15:                                     ; preds = %if.end.i.14
  %add19.i.15 = add i32 %add17.i.15, %mul.i
  %idxprom20.i.15 = zext i32 %add19.i.15 to i64
  %arrayidx21.i.15 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.15
  %31 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.15, align 16, !tbaa !27
  br label %if.end.i.15

if.end.i.15:                                      ; preds = %if.then.i.15, %if.end.i.14
  %last.i.sroa.47.2 = phi <4 x i32> [ %31, %if.then.i.15 ], [ %last.i.sroa.47.0, %if.end.i.14 ]
  %add28.i = add i32 %base.0.i6, 4096
  %cmp7.i = icmp ult i32 %add28.i, %per_cta
  br i1 %cmp7.i, label %for.cond11.i.preheader, label %for.cond34.i.preheader.loopexit, !llvm.loop !46
}

; Function Attrs: convergent mustprogress norecurse nounwind
define protected metaxgpu_kernel void @_Z12ceiling_readILi256ELi16EEvPVKDv4_jPS0_jjPj(ptr addrspace(1) noundef %input.coerce, ptr addrspace(1) nocapture noundef writeonly %output.coerce, i32 noundef %per_cta, i32 noundef %repeats, ptr addrspace(1) noundef %overlap.coerce) local_unnamed_addr #10 comdat {
entry:
  %cmp.not = icmp eq ptr addrspace(1) %overlap.coerce, null
  br i1 %cmp.not, label %if.end10, label %if.then

if.then:                                          ; preds = %entry
  %0 = tail call noundef range(i32 0, 1024) i32 @llvm.mxc.thread.id.x(), !range !26
  %cmp4 = icmp eq i32 %0, 0
  br i1 %cmp4, label %if.end.i27, label %if.end

if.end.i27:                                       ; preds = %if.then
  %1 = atomicrmw add ptr addrspace(1) %overlap.coerce, i32 1 syncscope("device-one-as") monotonic, align 4, !argrelate !31
  %add = add i32 %1, 1
  %add.ptr = getelementptr inbounds i8, ptr addrspace(1) %overlap.coerce, i64 4
  %2 = atomicrmw umax ptr addrspace(1) %add.ptr, i32 %add syncscope("device-one-as") monotonic, align 4, !argrelate !31
  %add.ptr8 = getelementptr inbounds i8, ptr addrspace(1) %overlap.coerce, i64 8
  %3 = atomicrmw add ptr addrspace(1) %add.ptr8, i32 1 syncscope("device-one-as") monotonic, align 4, !argrelate !31
  br label %if.end

if.end:                                           ; preds = %if.end.i27, %if.then
  fence syncscope("block") release
  tail call void @llvm.mxc.barrier()
  fence syncscope("block") acquire
  br label %if.end10

if.end10:                                         ; preds = %if.end, %entry
  %4 = tail call noundef range(i32 0, 2147483647) i32 @llvm.mxc.block.id.x(), !range !15
  %mul.i = mul i32 %4, %per_cta
  %cmp2.i50.not = icmp eq i32 %repeats, 0
  br i1 %cmp2.i50.not, label %for.cond34.i.preheader, label %for.cond6.i.preheader.lr.ph

for.cond6.i.preheader.lr.ph:                      ; preds = %if.end10
  %cmp7.i48.not = icmp eq i32 %per_cta, 0
  %5 = tail call range(i32 0, 1024) i32 @llvm.mxc.thread.id.x(), !range !26
  br i1 %cmp7.i48.not, label %for.cond34.i.preheader, label %for.cond6.i.preheader.us

for.cond6.i.preheader.us:                         ; preds = %for.cond6.i.preheader.lr.ph, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us
  %last.i.sroa.47.0 = phi <4 x i32> [ %last.i.sroa.47.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.44.0 = phi <4 x i32> [ %last.i.sroa.44.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.41.0 = phi <4 x i32> [ %last.i.sroa.41.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.38.0 = phi <4 x i32> [ %last.i.sroa.38.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.35.0 = phi <4 x i32> [ %last.i.sroa.35.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.32.0 = phi <4 x i32> [ %last.i.sroa.32.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.29.0 = phi <4 x i32> [ %last.i.sroa.29.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.26.0 = phi <4 x i32> [ %last.i.sroa.26.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.23.0 = phi <4 x i32> [ %last.i.sroa.23.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.20.0 = phi <4 x i32> [ %last.i.sroa.20.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.17.0 = phi <4 x i32> [ %last.i.sroa.17.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.14.0 = phi <4 x i32> [ %last.i.sroa.14.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.11.0 = phi <4 x i32> [ %last.i.sroa.11.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.8.0 = phi <4 x i32> [ %last.i.sroa.8.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.5.0 = phi <4 x i32> [ %last.i.sroa.5.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.0.0 = phi <4 x i32> [ %last.i.sroa.0.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %r.0.i51.us = phi i32 [ %inc31.i.us, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ 0, %for.cond6.i.preheader.lr.ph ]
  br label %for.cond11.i.preheader.us

if.then.i.us:                                     ; preds = %for.cond11.i.preheader.us
  %add19.i.us = add i32 %add.i.us, %mul.i
  %idxprom20.i.us = zext i32 %add19.i.us to i64
  %arrayidx21.i.us = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us
  %6 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us, align 16, !tbaa !27
  br label %if.end.i.us

if.end.i.us:                                      ; preds = %if.then.i.us, %for.cond11.i.preheader.us
  %last.i.sroa.0.1 = phi <4 x i32> [ %6, %if.then.i.us ], [ %last.i.sroa.0.2, %for.cond11.i.preheader.us ]
  %add17.i.us.1 = add nuw nsw i32 %add.i.us, 256
  %cmp18.i.us.1 = icmp ult i32 %add17.i.us.1, %per_cta
  br i1 %cmp18.i.us.1, label %if.then.i.us.1, label %if.end.i.us.1

if.then.i.us.1:                                   ; preds = %if.end.i.us
  %add19.i.us.1 = add i32 %add17.i.us.1, %mul.i
  %idxprom20.i.us.1 = zext i32 %add19.i.us.1 to i64
  %arrayidx21.i.us.1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.1
  %7 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.1, align 16, !tbaa !27
  br label %if.end.i.us.1

if.end.i.us.1:                                    ; preds = %if.then.i.us.1, %if.end.i.us
  %last.i.sroa.5.1 = phi <4 x i32> [ %7, %if.then.i.us.1 ], [ %last.i.sroa.5.2, %if.end.i.us ]
  %add17.i.us.2 = add nuw nsw i32 %add.i.us, 512
  %cmp18.i.us.2 = icmp ult i32 %add17.i.us.2, %per_cta
  br i1 %cmp18.i.us.2, label %if.then.i.us.2, label %if.end.i.us.2

if.then.i.us.2:                                   ; preds = %if.end.i.us.1
  %add19.i.us.2 = add i32 %add17.i.us.2, %mul.i
  %idxprom20.i.us.2 = zext i32 %add19.i.us.2 to i64
  %arrayidx21.i.us.2 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.2
  %8 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.2, align 16, !tbaa !27
  br label %if.end.i.us.2

if.end.i.us.2:                                    ; preds = %if.then.i.us.2, %if.end.i.us.1
  %last.i.sroa.8.1 = phi <4 x i32> [ %8, %if.then.i.us.2 ], [ %last.i.sroa.8.2, %if.end.i.us.1 ]
  %add17.i.us.3 = add nuw nsw i32 %add.i.us, 768
  %cmp18.i.us.3 = icmp ult i32 %add17.i.us.3, %per_cta
  br i1 %cmp18.i.us.3, label %if.then.i.us.3, label %if.end.i.us.3

if.then.i.us.3:                                   ; preds = %if.end.i.us.2
  %add19.i.us.3 = add i32 %add17.i.us.3, %mul.i
  %idxprom20.i.us.3 = zext i32 %add19.i.us.3 to i64
  %arrayidx21.i.us.3 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.3
  %9 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.3, align 16, !tbaa !27
  br label %if.end.i.us.3

if.end.i.us.3:                                    ; preds = %if.then.i.us.3, %if.end.i.us.2
  %last.i.sroa.11.1 = phi <4 x i32> [ %9, %if.then.i.us.3 ], [ %last.i.sroa.11.2, %if.end.i.us.2 ]
  %add17.i.us.4 = or disjoint i32 %add.i.us, 1024
  %cmp18.i.us.4 = icmp ult i32 %add17.i.us.4, %per_cta
  br i1 %cmp18.i.us.4, label %if.then.i.us.4, label %if.end.i.us.4

if.then.i.us.4:                                   ; preds = %if.end.i.us.3
  %add19.i.us.4 = add i32 %add17.i.us.4, %mul.i
  %idxprom20.i.us.4 = zext i32 %add19.i.us.4 to i64
  %arrayidx21.i.us.4 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.4
  %10 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.4, align 16, !tbaa !27
  br label %if.end.i.us.4

if.end.i.us.4:                                    ; preds = %if.then.i.us.4, %if.end.i.us.3
  %last.i.sroa.14.1 = phi <4 x i32> [ %10, %if.then.i.us.4 ], [ %last.i.sroa.14.2, %if.end.i.us.3 ]
  %add17.i.us.5 = add nuw nsw i32 %add.i.us, 1280
  %cmp18.i.us.5 = icmp ult i32 %add17.i.us.5, %per_cta
  br i1 %cmp18.i.us.5, label %if.then.i.us.5, label %if.end.i.us.5

if.then.i.us.5:                                   ; preds = %if.end.i.us.4
  %add19.i.us.5 = add i32 %add17.i.us.5, %mul.i
  %idxprom20.i.us.5 = zext i32 %add19.i.us.5 to i64
  %arrayidx21.i.us.5 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.5
  %11 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.5, align 16, !tbaa !27
  br label %if.end.i.us.5

if.end.i.us.5:                                    ; preds = %if.then.i.us.5, %if.end.i.us.4
  %last.i.sroa.17.1 = phi <4 x i32> [ %11, %if.then.i.us.5 ], [ %last.i.sroa.17.2, %if.end.i.us.4 ]
  %add17.i.us.6 = add nuw nsw i32 %add.i.us, 1536
  %cmp18.i.us.6 = icmp ult i32 %add17.i.us.6, %per_cta
  br i1 %cmp18.i.us.6, label %if.then.i.us.6, label %if.end.i.us.6

if.then.i.us.6:                                   ; preds = %if.end.i.us.5
  %add19.i.us.6 = add i32 %add17.i.us.6, %mul.i
  %idxprom20.i.us.6 = zext i32 %add19.i.us.6 to i64
  %arrayidx21.i.us.6 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.6
  %12 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.6, align 16, !tbaa !27
  br label %if.end.i.us.6

if.end.i.us.6:                                    ; preds = %if.then.i.us.6, %if.end.i.us.5
  %last.i.sroa.20.1 = phi <4 x i32> [ %12, %if.then.i.us.6 ], [ %last.i.sroa.20.2, %if.end.i.us.5 ]
  %add17.i.us.7 = add nuw nsw i32 %add.i.us, 1792
  %cmp18.i.us.7 = icmp ult i32 %add17.i.us.7, %per_cta
  br i1 %cmp18.i.us.7, label %if.then.i.us.7, label %if.end.i.us.7

if.then.i.us.7:                                   ; preds = %if.end.i.us.6
  %add19.i.us.7 = add i32 %add17.i.us.7, %mul.i
  %idxprom20.i.us.7 = zext i32 %add19.i.us.7 to i64
  %arrayidx21.i.us.7 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.7
  %13 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.7, align 16, !tbaa !27
  br label %if.end.i.us.7

if.end.i.us.7:                                    ; preds = %if.then.i.us.7, %if.end.i.us.6
  %last.i.sroa.23.1 = phi <4 x i32> [ %13, %if.then.i.us.7 ], [ %last.i.sroa.23.2, %if.end.i.us.6 ]
  %add17.i.us.8 = or disjoint i32 %add.i.us, 2048
  %cmp18.i.us.8 = icmp ult i32 %add17.i.us.8, %per_cta
  br i1 %cmp18.i.us.8, label %if.then.i.us.8, label %if.end.i.us.8

if.then.i.us.8:                                   ; preds = %if.end.i.us.7
  %add19.i.us.8 = add i32 %add17.i.us.8, %mul.i
  %idxprom20.i.us.8 = zext i32 %add19.i.us.8 to i64
  %arrayidx21.i.us.8 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.8
  %14 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.8, align 16, !tbaa !27
  br label %if.end.i.us.8

if.end.i.us.8:                                    ; preds = %if.then.i.us.8, %if.end.i.us.7
  %last.i.sroa.26.1 = phi <4 x i32> [ %14, %if.then.i.us.8 ], [ %last.i.sroa.26.2, %if.end.i.us.7 ]
  %add17.i.us.9 = add nuw nsw i32 %add.i.us, 2304
  %cmp18.i.us.9 = icmp ult i32 %add17.i.us.9, %per_cta
  br i1 %cmp18.i.us.9, label %if.then.i.us.9, label %if.end.i.us.9

if.then.i.us.9:                                   ; preds = %if.end.i.us.8
  %add19.i.us.9 = add i32 %add17.i.us.9, %mul.i
  %idxprom20.i.us.9 = zext i32 %add19.i.us.9 to i64
  %arrayidx21.i.us.9 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.9
  %15 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.9, align 16, !tbaa !27
  br label %if.end.i.us.9

if.end.i.us.9:                                    ; preds = %if.then.i.us.9, %if.end.i.us.8
  %last.i.sroa.29.1 = phi <4 x i32> [ %15, %if.then.i.us.9 ], [ %last.i.sroa.29.2, %if.end.i.us.8 ]
  %add17.i.us.10 = add nuw nsw i32 %add.i.us, 2560
  %cmp18.i.us.10 = icmp ult i32 %add17.i.us.10, %per_cta
  br i1 %cmp18.i.us.10, label %if.then.i.us.10, label %if.end.i.us.10

if.then.i.us.10:                                  ; preds = %if.end.i.us.9
  %add19.i.us.10 = add i32 %add17.i.us.10, %mul.i
  %idxprom20.i.us.10 = zext i32 %add19.i.us.10 to i64
  %arrayidx21.i.us.10 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.10
  %16 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.10, align 16, !tbaa !27
  br label %if.end.i.us.10

if.end.i.us.10:                                   ; preds = %if.then.i.us.10, %if.end.i.us.9
  %last.i.sroa.32.1 = phi <4 x i32> [ %16, %if.then.i.us.10 ], [ %last.i.sroa.32.2, %if.end.i.us.9 ]
  %add17.i.us.11 = add nuw nsw i32 %add.i.us, 2816
  %cmp18.i.us.11 = icmp ult i32 %add17.i.us.11, %per_cta
  br i1 %cmp18.i.us.11, label %if.then.i.us.11, label %if.end.i.us.11

if.then.i.us.11:                                  ; preds = %if.end.i.us.10
  %add19.i.us.11 = add i32 %add17.i.us.11, %mul.i
  %idxprom20.i.us.11 = zext i32 %add19.i.us.11 to i64
  %arrayidx21.i.us.11 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.11
  %17 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.11, align 16, !tbaa !27
  br label %if.end.i.us.11

if.end.i.us.11:                                   ; preds = %if.then.i.us.11, %if.end.i.us.10
  %last.i.sroa.35.1 = phi <4 x i32> [ %17, %if.then.i.us.11 ], [ %last.i.sroa.35.2, %if.end.i.us.10 ]
  %add17.i.us.12 = or disjoint i32 %add.i.us, 3072
  %cmp18.i.us.12 = icmp ult i32 %add17.i.us.12, %per_cta
  br i1 %cmp18.i.us.12, label %if.then.i.us.12, label %if.end.i.us.12

if.then.i.us.12:                                  ; preds = %if.end.i.us.11
  %add19.i.us.12 = add i32 %add17.i.us.12, %mul.i
  %idxprom20.i.us.12 = zext i32 %add19.i.us.12 to i64
  %arrayidx21.i.us.12 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.12
  %18 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.12, align 16, !tbaa !27
  br label %if.end.i.us.12

if.end.i.us.12:                                   ; preds = %if.then.i.us.12, %if.end.i.us.11
  %last.i.sroa.38.1 = phi <4 x i32> [ %18, %if.then.i.us.12 ], [ %last.i.sroa.38.2, %if.end.i.us.11 ]
  %add17.i.us.13 = add i32 %add.i.us, 3328
  %cmp18.i.us.13 = icmp ult i32 %add17.i.us.13, %per_cta
  br i1 %cmp18.i.us.13, label %if.then.i.us.13, label %if.end.i.us.13

if.then.i.us.13:                                  ; preds = %if.end.i.us.12
  %add19.i.us.13 = add i32 %add17.i.us.13, %mul.i
  %idxprom20.i.us.13 = zext i32 %add19.i.us.13 to i64
  %arrayidx21.i.us.13 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.13
  %19 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.13, align 16, !tbaa !27
  br label %if.end.i.us.13

if.end.i.us.13:                                   ; preds = %if.then.i.us.13, %if.end.i.us.12
  %last.i.sroa.41.1 = phi <4 x i32> [ %19, %if.then.i.us.13 ], [ %last.i.sroa.41.2, %if.end.i.us.12 ]
  %add17.i.us.14 = add i32 %add.i.us, 3584
  %cmp18.i.us.14 = icmp ult i32 %add17.i.us.14, %per_cta
  br i1 %cmp18.i.us.14, label %if.then.i.us.14, label %if.end.i.us.14

if.then.i.us.14:                                  ; preds = %if.end.i.us.13
  %add19.i.us.14 = add i32 %add17.i.us.14, %mul.i
  %idxprom20.i.us.14 = zext i32 %add19.i.us.14 to i64
  %arrayidx21.i.us.14 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.14
  %20 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.14, align 16, !tbaa !27
  br label %if.end.i.us.14

if.end.i.us.14:                                   ; preds = %if.then.i.us.14, %if.end.i.us.13
  %last.i.sroa.44.1 = phi <4 x i32> [ %20, %if.then.i.us.14 ], [ %last.i.sroa.44.2, %if.end.i.us.13 ]
  %add17.i.us.15 = add i32 %add.i.us, 3840
  %cmp18.i.us.15 = icmp ult i32 %add17.i.us.15, %per_cta
  br i1 %cmp18.i.us.15, label %if.then.i.us.15, label %if.end.i.us.15

if.then.i.us.15:                                  ; preds = %if.end.i.us.14
  %add19.i.us.15 = add i32 %add17.i.us.15, %mul.i
  %idxprom20.i.us.15 = zext i32 %add19.i.us.15 to i64
  %arrayidx21.i.us.15 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.15
  %21 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.15, align 16, !tbaa !27
  br label %if.end.i.us.15

if.end.i.us.15:                                   ; preds = %if.then.i.us.15, %if.end.i.us.14
  %last.i.sroa.47.1 = phi <4 x i32> [ %21, %if.then.i.us.15 ], [ %last.i.sroa.47.2, %if.end.i.us.14 ]
  %add28.i.us = add i32 %base.0.i49.us, 4096
  %cmp7.i.us = icmp ult i32 %add28.i.us, %per_cta
  br i1 %cmp7.i.us, label %for.cond11.i.preheader.us, label %for.cond6.i.for.cond.cleanup8.i_crit_edge.us, !llvm.loop !46

for.cond11.i.preheader.us:                        ; preds = %for.cond6.i.preheader.us, %if.end.i.us.15
  %last.i.sroa.47.2 = phi <4 x i32> [ %last.i.sroa.47.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.47.1, %if.end.i.us.15 ]
  %last.i.sroa.44.2 = phi <4 x i32> [ %last.i.sroa.44.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.44.1, %if.end.i.us.15 ]
  %last.i.sroa.41.2 = phi <4 x i32> [ %last.i.sroa.41.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.41.1, %if.end.i.us.15 ]
  %last.i.sroa.38.2 = phi <4 x i32> [ %last.i.sroa.38.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.38.1, %if.end.i.us.15 ]
  %last.i.sroa.35.2 = phi <4 x i32> [ %last.i.sroa.35.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.35.1, %if.end.i.us.15 ]
  %last.i.sroa.32.2 = phi <4 x i32> [ %last.i.sroa.32.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.32.1, %if.end.i.us.15 ]
  %last.i.sroa.29.2 = phi <4 x i32> [ %last.i.sroa.29.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.29.1, %if.end.i.us.15 ]
  %last.i.sroa.26.2 = phi <4 x i32> [ %last.i.sroa.26.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.26.1, %if.end.i.us.15 ]
  %last.i.sroa.23.2 = phi <4 x i32> [ %last.i.sroa.23.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.23.1, %if.end.i.us.15 ]
  %last.i.sroa.20.2 = phi <4 x i32> [ %last.i.sroa.20.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.20.1, %if.end.i.us.15 ]
  %last.i.sroa.17.2 = phi <4 x i32> [ %last.i.sroa.17.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.17.1, %if.end.i.us.15 ]
  %last.i.sroa.14.2 = phi <4 x i32> [ %last.i.sroa.14.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.14.1, %if.end.i.us.15 ]
  %last.i.sroa.11.2 = phi <4 x i32> [ %last.i.sroa.11.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.11.1, %if.end.i.us.15 ]
  %last.i.sroa.8.2 = phi <4 x i32> [ %last.i.sroa.8.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.8.1, %if.end.i.us.15 ]
  %last.i.sroa.5.2 = phi <4 x i32> [ %last.i.sroa.5.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.5.1, %if.end.i.us.15 ]
  %last.i.sroa.0.2 = phi <4 x i32> [ %last.i.sroa.0.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.0.1, %if.end.i.us.15 ]
  %base.0.i49.us = phi i32 [ 0, %for.cond6.i.preheader.us ], [ %add28.i.us, %if.end.i.us.15 ]
  %add.i.us = or disjoint i32 %base.0.i49.us, %5
  %cmp18.i.us = icmp ult i32 %add.i.us, %per_cta
  br i1 %cmp18.i.us, label %if.then.i.us, label %if.end.i.us

for.cond6.i.for.cond.cleanup8.i_crit_edge.us:     ; preds = %if.end.i.us.15
  %inc31.i.us = add nuw i32 %r.0.i51.us, 1
  %exitcond.not = icmp eq i32 %inc31.i.us, %repeats
  br i1 %exitcond.not, label %for.cond34.i.preheader, label %for.cond6.i.preheader.us, !llvm.loop !47

for.cond34.i.preheader:                           ; preds = %for.cond6.i.for.cond.cleanup8.i_crit_edge.us, %for.cond6.i.preheader.lr.ph, %if.end10
  %last.i.sroa.47.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.47.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.44.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.44.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.41.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.41.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.38.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.38.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.35.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.35.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.32.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.32.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.29.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.29.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.26.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.26.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.23.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.23.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.20.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.20.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.17.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.17.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.14.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.14.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.11.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.11.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.8.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.8.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.5.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.5.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.0.3 = phi <4 x i32> [ zeroinitializer, %if.end10 ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.0.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %xor.i.1 = xor <4 x i32> %last.i.sroa.5.3, %last.i.sroa.0.3
  %xor.i.2 = xor <4 x i32> %last.i.sroa.8.3, %xor.i.1
  %xor.i.3 = xor <4 x i32> %last.i.sroa.11.3, %xor.i.2
  %xor.i.4 = xor <4 x i32> %last.i.sroa.14.3, %xor.i.3
  %xor.i.5 = xor <4 x i32> %last.i.sroa.17.3, %xor.i.4
  %xor.i.6 = xor <4 x i32> %last.i.sroa.20.3, %xor.i.5
  %xor.i.7 = xor <4 x i32> %last.i.sroa.23.3, %xor.i.6
  %xor.i.8 = xor <4 x i32> %last.i.sroa.26.3, %xor.i.7
  %xor.i.9 = xor <4 x i32> %last.i.sroa.29.3, %xor.i.8
  %xor.i.10 = xor <4 x i32> %last.i.sroa.32.3, %xor.i.9
  %xor.i.11 = xor <4 x i32> %last.i.sroa.35.3, %xor.i.10
  %xor.i.12 = xor <4 x i32> %last.i.sroa.38.3, %xor.i.11
  %xor.i.13 = xor <4 x i32> %last.i.sroa.41.3, %xor.i.12
  %xor.i.14 = xor <4 x i32> %last.i.sroa.44.3, %xor.i.13
  %xor.i.15 = xor <4 x i32> %last.i.sroa.47.3, %xor.i.14
  %mul44.i = shl i32 %4, 8
  %22 = tail call noundef range(i32 0, 1024) i32 @llvm.mxc.thread.id.x(), !range !26
  %add46.i = add i32 %mul44.i, %22
  %idxprom47.i = zext i32 %add46.i to i64
  %arrayidx48.i = getelementptr inbounds <4 x i32>, ptr addrspace(1) %output.coerce, i64 %idxprom47.i
  store <4 x i32> %xor.i.15, ptr addrspace(1) %arrayidx48.i, align 16, !tbaa !27
  br i1 %cmp.not, label %if.end20, label %if.then12

if.then12:                                        ; preds = %for.cond34.i.preheader
  fence syncscope("block") release
  tail call void @llvm.mxc.barrier()
  fence syncscope("block") acquire
  %cmp14 = icmp eq i32 %22, 0
  br i1 %cmp14, label %if.then15, label %if.end20

if.then15:                                        ; preds = %if.then12
  %add.ptr16 = getelementptr inbounds i8, ptr addrspace(1) %overlap.coerce, i64 12
  %23 = atomicrmw add ptr addrspace(1) %add.ptr16, i32 1 syncscope("device-one-as") monotonic, align 4, !argrelate !31
  %24 = atomicrmw sub ptr addrspace(1) %overlap.coerce, i32 1 syncscope("device-one-as") monotonic, align 4, !argrelate !31
  br label %if.end20

if.end20:                                         ; preds = %if.then12, %if.then15, %for.cond34.i.preheader
  ret void
}

; Function Attrs: mustprogress nofree norecurse nounwind memory(argmem: readwrite, inaccessiblemem: readwrite)
define protected metaxgpu_kernel void @_Z12prewarm_readILi256ELi32EEvPVKDv4_jPS0_j(ptr addrspace(1) noundef %input.coerce, ptr addrspace(1) nocapture noundef writeonly %output.coerce, i32 noundef %per_cta) local_unnamed_addr #9 comdat {
entry:
  %0 = tail call noundef range(i32 0, 2147483647) i32 @llvm.mxc.block.id.x(), !range !15
  %mul.i = mul i32 %0, %per_cta
  %cmp7.i5.not = icmp eq i32 %per_cta, 0
  %.pre = tail call noundef range(i32 0, 1024) i32 @llvm.mxc.thread.id.x(), !range !26
  br i1 %cmp7.i5.not, label %for.cond34.i.preheader, label %for.cond11.i.preheader

for.cond11.i.preheader:                           ; preds = %entry, %if.end.i.31
  %last.i.sroa.95.0 = phi <4 x i32> [ %last.i.sroa.95.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.92.0 = phi <4 x i32> [ %last.i.sroa.92.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.89.0 = phi <4 x i32> [ %last.i.sroa.89.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.86.0 = phi <4 x i32> [ %last.i.sroa.86.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.83.0 = phi <4 x i32> [ %last.i.sroa.83.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.80.0 = phi <4 x i32> [ %last.i.sroa.80.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.77.0 = phi <4 x i32> [ %last.i.sroa.77.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.74.0 = phi <4 x i32> [ %last.i.sroa.74.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.71.0 = phi <4 x i32> [ %last.i.sroa.71.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.68.0 = phi <4 x i32> [ %last.i.sroa.68.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.65.0 = phi <4 x i32> [ %last.i.sroa.65.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.62.0 = phi <4 x i32> [ %last.i.sroa.62.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.59.0 = phi <4 x i32> [ %last.i.sroa.59.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.56.0 = phi <4 x i32> [ %last.i.sroa.56.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.53.0 = phi <4 x i32> [ %last.i.sroa.53.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.50.0 = phi <4 x i32> [ %last.i.sroa.50.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.47.0 = phi <4 x i32> [ %last.i.sroa.47.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.44.0 = phi <4 x i32> [ %last.i.sroa.44.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.41.0 = phi <4 x i32> [ %last.i.sroa.41.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.38.0 = phi <4 x i32> [ %last.i.sroa.38.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.35.0 = phi <4 x i32> [ %last.i.sroa.35.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.32.0 = phi <4 x i32> [ %last.i.sroa.32.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.29.0 = phi <4 x i32> [ %last.i.sroa.29.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.26.0 = phi <4 x i32> [ %last.i.sroa.26.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.23.0 = phi <4 x i32> [ %last.i.sroa.23.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.20.0 = phi <4 x i32> [ %last.i.sroa.20.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.17.0 = phi <4 x i32> [ %last.i.sroa.17.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.14.0 = phi <4 x i32> [ %last.i.sroa.14.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.11.0 = phi <4 x i32> [ %last.i.sroa.11.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.8.0 = phi <4 x i32> [ %last.i.sroa.8.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.5.0 = phi <4 x i32> [ %last.i.sroa.5.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %last.i.sroa.0.0 = phi <4 x i32> [ %last.i.sroa.0.2, %if.end.i.31 ], [ zeroinitializer, %entry ]
  %base.0.i6 = phi i32 [ %add28.i, %if.end.i.31 ], [ 0, %entry ]
  %add.i = or disjoint i32 %base.0.i6, %.pre
  %cmp18.i = icmp ult i32 %add.i, %per_cta
  br i1 %cmp18.i, label %if.then.i, label %if.end.i

for.cond34.i.preheader.loopexit:                  ; preds = %if.end.i.31
  %1 = xor <4 x i32> %last.i.sroa.5.2, %last.i.sroa.0.2
  %2 = xor <4 x i32> %last.i.sroa.8.2, %1
  %3 = xor <4 x i32> %last.i.sroa.11.2, %2
  %4 = xor <4 x i32> %last.i.sroa.14.2, %3
  %5 = xor <4 x i32> %last.i.sroa.17.2, %4
  %6 = xor <4 x i32> %last.i.sroa.20.2, %5
  %7 = xor <4 x i32> %last.i.sroa.23.2, %6
  %8 = xor <4 x i32> %last.i.sroa.26.2, %7
  %9 = xor <4 x i32> %last.i.sroa.29.2, %8
  %10 = xor <4 x i32> %last.i.sroa.32.2, %9
  %11 = xor <4 x i32> %last.i.sroa.35.2, %10
  %12 = xor <4 x i32> %last.i.sroa.38.2, %11
  %13 = xor <4 x i32> %last.i.sroa.41.2, %12
  %14 = xor <4 x i32> %last.i.sroa.44.2, %13
  %15 = xor <4 x i32> %last.i.sroa.47.2, %14
  %16 = xor <4 x i32> %last.i.sroa.50.2, %15
  %17 = xor <4 x i32> %last.i.sroa.53.2, %16
  %18 = xor <4 x i32> %last.i.sroa.56.2, %17
  %19 = xor <4 x i32> %last.i.sroa.59.2, %18
  %20 = xor <4 x i32> %last.i.sroa.62.2, %19
  %21 = xor <4 x i32> %last.i.sroa.65.2, %20
  %22 = xor <4 x i32> %last.i.sroa.68.2, %21
  %23 = xor <4 x i32> %last.i.sroa.71.2, %22
  %24 = xor <4 x i32> %last.i.sroa.74.2, %23
  %25 = xor <4 x i32> %last.i.sroa.77.2, %24
  %26 = xor <4 x i32> %last.i.sroa.80.2, %25
  %27 = xor <4 x i32> %last.i.sroa.83.2, %26
  %28 = xor <4 x i32> %last.i.sroa.86.2, %27
  %29 = xor <4 x i32> %last.i.sroa.89.2, %28
  %30 = xor <4 x i32> %last.i.sroa.92.2, %29
  %31 = xor <4 x i32> %last.i.sroa.95.2, %30
  br label %for.cond34.i.preheader

for.cond34.i.preheader:                           ; preds = %entry, %for.cond34.i.preheader.loopexit
  %xor.i.31 = phi <4 x i32> [ %31, %for.cond34.i.preheader.loopexit ], [ zeroinitializer, %entry ]
  %mul44.i = shl i32 %0, 8
  %add46.i = add i32 %mul44.i, %.pre
  %idxprom47.i = zext i32 %add46.i to i64
  %arrayidx48.i = getelementptr inbounds <4 x i32>, ptr addrspace(1) %output.coerce, i64 %idxprom47.i
  store <4 x i32> %xor.i.31, ptr addrspace(1) %arrayidx48.i, align 16, !tbaa !27
  ret void

if.then.i:                                        ; preds = %for.cond11.i.preheader
  %add19.i = add i32 %add.i, %mul.i
  %idxprom20.i = zext i32 %add19.i to i64
  %arrayidx21.i = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i
  %32 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i, align 16, !tbaa !27
  br label %if.end.i

if.end.i:                                         ; preds = %if.then.i, %for.cond11.i.preheader
  %last.i.sroa.0.2 = phi <4 x i32> [ %32, %if.then.i ], [ %last.i.sroa.0.0, %for.cond11.i.preheader ]
  %add17.i.1 = add nuw nsw i32 %add.i, 256
  %cmp18.i.1 = icmp ult i32 %add17.i.1, %per_cta
  br i1 %cmp18.i.1, label %if.then.i.1, label %if.end.i.1

if.then.i.1:                                      ; preds = %if.end.i
  %add19.i.1 = add i32 %add17.i.1, %mul.i
  %idxprom20.i.1 = zext i32 %add19.i.1 to i64
  %arrayidx21.i.1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.1
  %33 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.1, align 16, !tbaa !27
  br label %if.end.i.1

if.end.i.1:                                       ; preds = %if.then.i.1, %if.end.i
  %last.i.sroa.5.2 = phi <4 x i32> [ %33, %if.then.i.1 ], [ %last.i.sroa.5.0, %if.end.i ]
  %add17.i.2 = add nuw nsw i32 %add.i, 512
  %cmp18.i.2 = icmp ult i32 %add17.i.2, %per_cta
  br i1 %cmp18.i.2, label %if.then.i.2, label %if.end.i.2

if.then.i.2:                                      ; preds = %if.end.i.1
  %add19.i.2 = add i32 %add17.i.2, %mul.i
  %idxprom20.i.2 = zext i32 %add19.i.2 to i64
  %arrayidx21.i.2 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.2
  %34 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.2, align 16, !tbaa !27
  br label %if.end.i.2

if.end.i.2:                                       ; preds = %if.then.i.2, %if.end.i.1
  %last.i.sroa.8.2 = phi <4 x i32> [ %34, %if.then.i.2 ], [ %last.i.sroa.8.0, %if.end.i.1 ]
  %add17.i.3 = add nuw nsw i32 %add.i, 768
  %cmp18.i.3 = icmp ult i32 %add17.i.3, %per_cta
  br i1 %cmp18.i.3, label %if.then.i.3, label %if.end.i.3

if.then.i.3:                                      ; preds = %if.end.i.2
  %add19.i.3 = add i32 %add17.i.3, %mul.i
  %idxprom20.i.3 = zext i32 %add19.i.3 to i64
  %arrayidx21.i.3 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.3
  %35 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.3, align 16, !tbaa !27
  br label %if.end.i.3

if.end.i.3:                                       ; preds = %if.then.i.3, %if.end.i.2
  %last.i.sroa.11.2 = phi <4 x i32> [ %35, %if.then.i.3 ], [ %last.i.sroa.11.0, %if.end.i.2 ]
  %add17.i.4 = or disjoint i32 %add.i, 1024
  %cmp18.i.4 = icmp ult i32 %add17.i.4, %per_cta
  br i1 %cmp18.i.4, label %if.then.i.4, label %if.end.i.4

if.then.i.4:                                      ; preds = %if.end.i.3
  %add19.i.4 = add i32 %add17.i.4, %mul.i
  %idxprom20.i.4 = zext i32 %add19.i.4 to i64
  %arrayidx21.i.4 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.4
  %36 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.4, align 16, !tbaa !27
  br label %if.end.i.4

if.end.i.4:                                       ; preds = %if.then.i.4, %if.end.i.3
  %last.i.sroa.14.2 = phi <4 x i32> [ %36, %if.then.i.4 ], [ %last.i.sroa.14.0, %if.end.i.3 ]
  %add17.i.5 = add nuw nsw i32 %add.i, 1280
  %cmp18.i.5 = icmp ult i32 %add17.i.5, %per_cta
  br i1 %cmp18.i.5, label %if.then.i.5, label %if.end.i.5

if.then.i.5:                                      ; preds = %if.end.i.4
  %add19.i.5 = add i32 %add17.i.5, %mul.i
  %idxprom20.i.5 = zext i32 %add19.i.5 to i64
  %arrayidx21.i.5 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.5
  %37 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.5, align 16, !tbaa !27
  br label %if.end.i.5

if.end.i.5:                                       ; preds = %if.then.i.5, %if.end.i.4
  %last.i.sroa.17.2 = phi <4 x i32> [ %37, %if.then.i.5 ], [ %last.i.sroa.17.0, %if.end.i.4 ]
  %add17.i.6 = add nuw nsw i32 %add.i, 1536
  %cmp18.i.6 = icmp ult i32 %add17.i.6, %per_cta
  br i1 %cmp18.i.6, label %if.then.i.6, label %if.end.i.6

if.then.i.6:                                      ; preds = %if.end.i.5
  %add19.i.6 = add i32 %add17.i.6, %mul.i
  %idxprom20.i.6 = zext i32 %add19.i.6 to i64
  %arrayidx21.i.6 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.6
  %38 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.6, align 16, !tbaa !27
  br label %if.end.i.6

if.end.i.6:                                       ; preds = %if.then.i.6, %if.end.i.5
  %last.i.sroa.20.2 = phi <4 x i32> [ %38, %if.then.i.6 ], [ %last.i.sroa.20.0, %if.end.i.5 ]
  %add17.i.7 = add nuw nsw i32 %add.i, 1792
  %cmp18.i.7 = icmp ult i32 %add17.i.7, %per_cta
  br i1 %cmp18.i.7, label %if.then.i.7, label %if.end.i.7

if.then.i.7:                                      ; preds = %if.end.i.6
  %add19.i.7 = add i32 %add17.i.7, %mul.i
  %idxprom20.i.7 = zext i32 %add19.i.7 to i64
  %arrayidx21.i.7 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.7
  %39 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.7, align 16, !tbaa !27
  br label %if.end.i.7

if.end.i.7:                                       ; preds = %if.then.i.7, %if.end.i.6
  %last.i.sroa.23.2 = phi <4 x i32> [ %39, %if.then.i.7 ], [ %last.i.sroa.23.0, %if.end.i.6 ]
  %add17.i.8 = or disjoint i32 %add.i, 2048
  %cmp18.i.8 = icmp ult i32 %add17.i.8, %per_cta
  br i1 %cmp18.i.8, label %if.then.i.8, label %if.end.i.8

if.then.i.8:                                      ; preds = %if.end.i.7
  %add19.i.8 = add i32 %add17.i.8, %mul.i
  %idxprom20.i.8 = zext i32 %add19.i.8 to i64
  %arrayidx21.i.8 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.8
  %40 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.8, align 16, !tbaa !27
  br label %if.end.i.8

if.end.i.8:                                       ; preds = %if.then.i.8, %if.end.i.7
  %last.i.sroa.26.2 = phi <4 x i32> [ %40, %if.then.i.8 ], [ %last.i.sroa.26.0, %if.end.i.7 ]
  %add17.i.9 = add nuw nsw i32 %add.i, 2304
  %cmp18.i.9 = icmp ult i32 %add17.i.9, %per_cta
  br i1 %cmp18.i.9, label %if.then.i.9, label %if.end.i.9

if.then.i.9:                                      ; preds = %if.end.i.8
  %add19.i.9 = add i32 %add17.i.9, %mul.i
  %idxprom20.i.9 = zext i32 %add19.i.9 to i64
  %arrayidx21.i.9 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.9
  %41 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.9, align 16, !tbaa !27
  br label %if.end.i.9

if.end.i.9:                                       ; preds = %if.then.i.9, %if.end.i.8
  %last.i.sroa.29.2 = phi <4 x i32> [ %41, %if.then.i.9 ], [ %last.i.sroa.29.0, %if.end.i.8 ]
  %add17.i.10 = add nuw nsw i32 %add.i, 2560
  %cmp18.i.10 = icmp ult i32 %add17.i.10, %per_cta
  br i1 %cmp18.i.10, label %if.then.i.10, label %if.end.i.10

if.then.i.10:                                     ; preds = %if.end.i.9
  %add19.i.10 = add i32 %add17.i.10, %mul.i
  %idxprom20.i.10 = zext i32 %add19.i.10 to i64
  %arrayidx21.i.10 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.10
  %42 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.10, align 16, !tbaa !27
  br label %if.end.i.10

if.end.i.10:                                      ; preds = %if.then.i.10, %if.end.i.9
  %last.i.sroa.32.2 = phi <4 x i32> [ %42, %if.then.i.10 ], [ %last.i.sroa.32.0, %if.end.i.9 ]
  %add17.i.11 = add nuw nsw i32 %add.i, 2816
  %cmp18.i.11 = icmp ult i32 %add17.i.11, %per_cta
  br i1 %cmp18.i.11, label %if.then.i.11, label %if.end.i.11

if.then.i.11:                                     ; preds = %if.end.i.10
  %add19.i.11 = add i32 %add17.i.11, %mul.i
  %idxprom20.i.11 = zext i32 %add19.i.11 to i64
  %arrayidx21.i.11 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.11
  %43 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.11, align 16, !tbaa !27
  br label %if.end.i.11

if.end.i.11:                                      ; preds = %if.then.i.11, %if.end.i.10
  %last.i.sroa.35.2 = phi <4 x i32> [ %43, %if.then.i.11 ], [ %last.i.sroa.35.0, %if.end.i.10 ]
  %add17.i.12 = or disjoint i32 %add.i, 3072
  %cmp18.i.12 = icmp ult i32 %add17.i.12, %per_cta
  br i1 %cmp18.i.12, label %if.then.i.12, label %if.end.i.12

if.then.i.12:                                     ; preds = %if.end.i.11
  %add19.i.12 = add i32 %add17.i.12, %mul.i
  %idxprom20.i.12 = zext i32 %add19.i.12 to i64
  %arrayidx21.i.12 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.12
  %44 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.12, align 16, !tbaa !27
  br label %if.end.i.12

if.end.i.12:                                      ; preds = %if.then.i.12, %if.end.i.11
  %last.i.sroa.38.2 = phi <4 x i32> [ %44, %if.then.i.12 ], [ %last.i.sroa.38.0, %if.end.i.11 ]
  %add17.i.13 = add nuw nsw i32 %add.i, 3328
  %cmp18.i.13 = icmp ult i32 %add17.i.13, %per_cta
  br i1 %cmp18.i.13, label %if.then.i.13, label %if.end.i.13

if.then.i.13:                                     ; preds = %if.end.i.12
  %add19.i.13 = add i32 %add17.i.13, %mul.i
  %idxprom20.i.13 = zext i32 %add19.i.13 to i64
  %arrayidx21.i.13 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.13
  %45 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.13, align 16, !tbaa !27
  br label %if.end.i.13

if.end.i.13:                                      ; preds = %if.then.i.13, %if.end.i.12
  %last.i.sroa.41.2 = phi <4 x i32> [ %45, %if.then.i.13 ], [ %last.i.sroa.41.0, %if.end.i.12 ]
  %add17.i.14 = add nuw nsw i32 %add.i, 3584
  %cmp18.i.14 = icmp ult i32 %add17.i.14, %per_cta
  br i1 %cmp18.i.14, label %if.then.i.14, label %if.end.i.14

if.then.i.14:                                     ; preds = %if.end.i.13
  %add19.i.14 = add i32 %add17.i.14, %mul.i
  %idxprom20.i.14 = zext i32 %add19.i.14 to i64
  %arrayidx21.i.14 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.14
  %46 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.14, align 16, !tbaa !27
  br label %if.end.i.14

if.end.i.14:                                      ; preds = %if.then.i.14, %if.end.i.13
  %last.i.sroa.44.2 = phi <4 x i32> [ %46, %if.then.i.14 ], [ %last.i.sroa.44.0, %if.end.i.13 ]
  %add17.i.15 = add nuw nsw i32 %add.i, 3840
  %cmp18.i.15 = icmp ult i32 %add17.i.15, %per_cta
  br i1 %cmp18.i.15, label %if.then.i.15, label %if.end.i.15

if.then.i.15:                                     ; preds = %if.end.i.14
  %add19.i.15 = add i32 %add17.i.15, %mul.i
  %idxprom20.i.15 = zext i32 %add19.i.15 to i64
  %arrayidx21.i.15 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.15
  %47 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.15, align 16, !tbaa !27
  br label %if.end.i.15

if.end.i.15:                                      ; preds = %if.then.i.15, %if.end.i.14
  %last.i.sroa.47.2 = phi <4 x i32> [ %47, %if.then.i.15 ], [ %last.i.sroa.47.0, %if.end.i.14 ]
  %add17.i.16 = or disjoint i32 %add.i, 4096
  %cmp18.i.16 = icmp ult i32 %add17.i.16, %per_cta
  br i1 %cmp18.i.16, label %if.then.i.16, label %if.end.i.16

if.then.i.16:                                     ; preds = %if.end.i.15
  %add19.i.16 = add i32 %add17.i.16, %mul.i
  %idxprom20.i.16 = zext i32 %add19.i.16 to i64
  %arrayidx21.i.16 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.16
  %48 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.16, align 16, !tbaa !27
  br label %if.end.i.16

if.end.i.16:                                      ; preds = %if.then.i.16, %if.end.i.15
  %last.i.sroa.50.2 = phi <4 x i32> [ %48, %if.then.i.16 ], [ %last.i.sroa.50.0, %if.end.i.15 ]
  %add17.i.17 = add nuw nsw i32 %add.i, 4352
  %cmp18.i.17 = icmp ult i32 %add17.i.17, %per_cta
  br i1 %cmp18.i.17, label %if.then.i.17, label %if.end.i.17

if.then.i.17:                                     ; preds = %if.end.i.16
  %add19.i.17 = add i32 %add17.i.17, %mul.i
  %idxprom20.i.17 = zext i32 %add19.i.17 to i64
  %arrayidx21.i.17 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.17
  %49 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.17, align 16, !tbaa !27
  br label %if.end.i.17

if.end.i.17:                                      ; preds = %if.then.i.17, %if.end.i.16
  %last.i.sroa.53.2 = phi <4 x i32> [ %49, %if.then.i.17 ], [ %last.i.sroa.53.0, %if.end.i.16 ]
  %add17.i.18 = add nuw nsw i32 %add.i, 4608
  %cmp18.i.18 = icmp ult i32 %add17.i.18, %per_cta
  br i1 %cmp18.i.18, label %if.then.i.18, label %if.end.i.18

if.then.i.18:                                     ; preds = %if.end.i.17
  %add19.i.18 = add i32 %add17.i.18, %mul.i
  %idxprom20.i.18 = zext i32 %add19.i.18 to i64
  %arrayidx21.i.18 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.18
  %50 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.18, align 16, !tbaa !27
  br label %if.end.i.18

if.end.i.18:                                      ; preds = %if.then.i.18, %if.end.i.17
  %last.i.sroa.56.2 = phi <4 x i32> [ %50, %if.then.i.18 ], [ %last.i.sroa.56.0, %if.end.i.17 ]
  %add17.i.19 = add nuw nsw i32 %add.i, 4864
  %cmp18.i.19 = icmp ult i32 %add17.i.19, %per_cta
  br i1 %cmp18.i.19, label %if.then.i.19, label %if.end.i.19

if.then.i.19:                                     ; preds = %if.end.i.18
  %add19.i.19 = add i32 %add17.i.19, %mul.i
  %idxprom20.i.19 = zext i32 %add19.i.19 to i64
  %arrayidx21.i.19 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.19
  %51 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.19, align 16, !tbaa !27
  br label %if.end.i.19

if.end.i.19:                                      ; preds = %if.then.i.19, %if.end.i.18
  %last.i.sroa.59.2 = phi <4 x i32> [ %51, %if.then.i.19 ], [ %last.i.sroa.59.0, %if.end.i.18 ]
  %add17.i.20 = or disjoint i32 %add.i, 5120
  %cmp18.i.20 = icmp ult i32 %add17.i.20, %per_cta
  br i1 %cmp18.i.20, label %if.then.i.20, label %if.end.i.20

if.then.i.20:                                     ; preds = %if.end.i.19
  %add19.i.20 = add i32 %add17.i.20, %mul.i
  %idxprom20.i.20 = zext i32 %add19.i.20 to i64
  %arrayidx21.i.20 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.20
  %52 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.20, align 16, !tbaa !27
  br label %if.end.i.20

if.end.i.20:                                      ; preds = %if.then.i.20, %if.end.i.19
  %last.i.sroa.62.2 = phi <4 x i32> [ %52, %if.then.i.20 ], [ %last.i.sroa.62.0, %if.end.i.19 ]
  %add17.i.21 = add nuw nsw i32 %add.i, 5376
  %cmp18.i.21 = icmp ult i32 %add17.i.21, %per_cta
  br i1 %cmp18.i.21, label %if.then.i.21, label %if.end.i.21

if.then.i.21:                                     ; preds = %if.end.i.20
  %add19.i.21 = add i32 %add17.i.21, %mul.i
  %idxprom20.i.21 = zext i32 %add19.i.21 to i64
  %arrayidx21.i.21 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.21
  %53 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.21, align 16, !tbaa !27
  br label %if.end.i.21

if.end.i.21:                                      ; preds = %if.then.i.21, %if.end.i.20
  %last.i.sroa.65.2 = phi <4 x i32> [ %53, %if.then.i.21 ], [ %last.i.sroa.65.0, %if.end.i.20 ]
  %add17.i.22 = add nuw nsw i32 %add.i, 5632
  %cmp18.i.22 = icmp ult i32 %add17.i.22, %per_cta
  br i1 %cmp18.i.22, label %if.then.i.22, label %if.end.i.22

if.then.i.22:                                     ; preds = %if.end.i.21
  %add19.i.22 = add i32 %add17.i.22, %mul.i
  %idxprom20.i.22 = zext i32 %add19.i.22 to i64
  %arrayidx21.i.22 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.22
  %54 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.22, align 16, !tbaa !27
  br label %if.end.i.22

if.end.i.22:                                      ; preds = %if.then.i.22, %if.end.i.21
  %last.i.sroa.68.2 = phi <4 x i32> [ %54, %if.then.i.22 ], [ %last.i.sroa.68.0, %if.end.i.21 ]
  %add17.i.23 = add nuw nsw i32 %add.i, 5888
  %cmp18.i.23 = icmp ult i32 %add17.i.23, %per_cta
  br i1 %cmp18.i.23, label %if.then.i.23, label %if.end.i.23

if.then.i.23:                                     ; preds = %if.end.i.22
  %add19.i.23 = add i32 %add17.i.23, %mul.i
  %idxprom20.i.23 = zext i32 %add19.i.23 to i64
  %arrayidx21.i.23 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.23
  %55 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.23, align 16, !tbaa !27
  br label %if.end.i.23

if.end.i.23:                                      ; preds = %if.then.i.23, %if.end.i.22
  %last.i.sroa.71.2 = phi <4 x i32> [ %55, %if.then.i.23 ], [ %last.i.sroa.71.0, %if.end.i.22 ]
  %add17.i.24 = or disjoint i32 %add.i, 6144
  %cmp18.i.24 = icmp ult i32 %add17.i.24, %per_cta
  br i1 %cmp18.i.24, label %if.then.i.24, label %if.end.i.24

if.then.i.24:                                     ; preds = %if.end.i.23
  %add19.i.24 = add i32 %add17.i.24, %mul.i
  %idxprom20.i.24 = zext i32 %add19.i.24 to i64
  %arrayidx21.i.24 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.24
  %56 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.24, align 16, !tbaa !27
  br label %if.end.i.24

if.end.i.24:                                      ; preds = %if.then.i.24, %if.end.i.23
  %last.i.sroa.74.2 = phi <4 x i32> [ %56, %if.then.i.24 ], [ %last.i.sroa.74.0, %if.end.i.23 ]
  %add17.i.25 = add nuw nsw i32 %add.i, 6400
  %cmp18.i.25 = icmp ult i32 %add17.i.25, %per_cta
  br i1 %cmp18.i.25, label %if.then.i.25, label %if.end.i.25

if.then.i.25:                                     ; preds = %if.end.i.24
  %add19.i.25 = add i32 %add17.i.25, %mul.i
  %idxprom20.i.25 = zext i32 %add19.i.25 to i64
  %arrayidx21.i.25 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.25
  %57 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.25, align 16, !tbaa !27
  br label %if.end.i.25

if.end.i.25:                                      ; preds = %if.then.i.25, %if.end.i.24
  %last.i.sroa.77.2 = phi <4 x i32> [ %57, %if.then.i.25 ], [ %last.i.sroa.77.0, %if.end.i.24 ]
  %add17.i.26 = add nuw nsw i32 %add.i, 6656
  %cmp18.i.26 = icmp ult i32 %add17.i.26, %per_cta
  br i1 %cmp18.i.26, label %if.then.i.26, label %if.end.i.26

if.then.i.26:                                     ; preds = %if.end.i.25
  %add19.i.26 = add i32 %add17.i.26, %mul.i
  %idxprom20.i.26 = zext i32 %add19.i.26 to i64
  %arrayidx21.i.26 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.26
  %58 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.26, align 16, !tbaa !27
  br label %if.end.i.26

if.end.i.26:                                      ; preds = %if.then.i.26, %if.end.i.25
  %last.i.sroa.80.2 = phi <4 x i32> [ %58, %if.then.i.26 ], [ %last.i.sroa.80.0, %if.end.i.25 ]
  %add17.i.27 = add nuw nsw i32 %add.i, 6912
  %cmp18.i.27 = icmp ult i32 %add17.i.27, %per_cta
  br i1 %cmp18.i.27, label %if.then.i.27, label %if.end.i.27

if.then.i.27:                                     ; preds = %if.end.i.26
  %add19.i.27 = add i32 %add17.i.27, %mul.i
  %idxprom20.i.27 = zext i32 %add19.i.27 to i64
  %arrayidx21.i.27 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.27
  %59 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.27, align 16, !tbaa !27
  br label %if.end.i.27

if.end.i.27:                                      ; preds = %if.then.i.27, %if.end.i.26
  %last.i.sroa.83.2 = phi <4 x i32> [ %59, %if.then.i.27 ], [ %last.i.sroa.83.0, %if.end.i.26 ]
  %add17.i.28 = or disjoint i32 %add.i, 7168
  %cmp18.i.28 = icmp ult i32 %add17.i.28, %per_cta
  br i1 %cmp18.i.28, label %if.then.i.28, label %if.end.i.28

if.then.i.28:                                     ; preds = %if.end.i.27
  %add19.i.28 = add i32 %add17.i.28, %mul.i
  %idxprom20.i.28 = zext i32 %add19.i.28 to i64
  %arrayidx21.i.28 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.28
  %60 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.28, align 16, !tbaa !27
  br label %if.end.i.28

if.end.i.28:                                      ; preds = %if.then.i.28, %if.end.i.27
  %last.i.sroa.86.2 = phi <4 x i32> [ %60, %if.then.i.28 ], [ %last.i.sroa.86.0, %if.end.i.27 ]
  %add17.i.29 = add i32 %add.i, 7424
  %cmp18.i.29 = icmp ult i32 %add17.i.29, %per_cta
  br i1 %cmp18.i.29, label %if.then.i.29, label %if.end.i.29

if.then.i.29:                                     ; preds = %if.end.i.28
  %add19.i.29 = add i32 %add17.i.29, %mul.i
  %idxprom20.i.29 = zext i32 %add19.i.29 to i64
  %arrayidx21.i.29 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.29
  %61 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.29, align 16, !tbaa !27
  br label %if.end.i.29

if.end.i.29:                                      ; preds = %if.then.i.29, %if.end.i.28
  %last.i.sroa.89.2 = phi <4 x i32> [ %61, %if.then.i.29 ], [ %last.i.sroa.89.0, %if.end.i.28 ]
  %add17.i.30 = add i32 %add.i, 7680
  %cmp18.i.30 = icmp ult i32 %add17.i.30, %per_cta
  br i1 %cmp18.i.30, label %if.then.i.30, label %if.end.i.30

if.then.i.30:                                     ; preds = %if.end.i.29
  %add19.i.30 = add i32 %add17.i.30, %mul.i
  %idxprom20.i.30 = zext i32 %add19.i.30 to i64
  %arrayidx21.i.30 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.30
  %62 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.30, align 16, !tbaa !27
  br label %if.end.i.30

if.end.i.30:                                      ; preds = %if.then.i.30, %if.end.i.29
  %last.i.sroa.92.2 = phi <4 x i32> [ %62, %if.then.i.30 ], [ %last.i.sroa.92.0, %if.end.i.29 ]
  %add17.i.31 = add i32 %add.i, 7936
  %cmp18.i.31 = icmp ult i32 %add17.i.31, %per_cta
  br i1 %cmp18.i.31, label %if.then.i.31, label %if.end.i.31

if.then.i.31:                                     ; preds = %if.end.i.30
  %add19.i.31 = add i32 %add17.i.31, %mul.i
  %idxprom20.i.31 = zext i32 %add19.i.31 to i64
  %arrayidx21.i.31 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.31
  %63 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.31, align 16, !tbaa !27
  br label %if.end.i.31

if.end.i.31:                                      ; preds = %if.then.i.31, %if.end.i.30
  %last.i.sroa.95.2 = phi <4 x i32> [ %63, %if.then.i.31 ], [ %last.i.sroa.95.0, %if.end.i.30 ]
  %add28.i = add i32 %base.0.i6, 8192
  %cmp7.i = icmp ult i32 %add28.i, %per_cta
  br i1 %cmp7.i, label %for.cond11.i.preheader, label %for.cond34.i.preheader.loopexit, !llvm.loop !48
}

; Function Attrs: convergent mustprogress norecurse nounwind
define protected metaxgpu_kernel void @_Z12ceiling_readILi256ELi32EEvPVKDv4_jPS0_jjPj(ptr addrspace(1) noundef %input.coerce, ptr addrspace(1) nocapture noundef writeonly %output.coerce, i32 noundef %per_cta, i32 noundef %repeats, ptr addrspace(1) noundef %overlap.coerce) local_unnamed_addr #10 comdat {
entry:
  %cmp.not = icmp eq ptr addrspace(1) %overlap.coerce, null
  br i1 %cmp.not, label %if.end10, label %if.then

if.then:                                          ; preds = %entry
  %0 = tail call noundef range(i32 0, 1024) i32 @llvm.mxc.thread.id.x(), !range !26
  %cmp4 = icmp eq i32 %0, 0
  br i1 %cmp4, label %if.end.i27, label %if.end

if.end.i27:                                       ; preds = %if.then
  %1 = atomicrmw add ptr addrspace(1) %overlap.coerce, i32 1 syncscope("device-one-as") monotonic, align 4, !argrelate !31
  %add = add i32 %1, 1
  %add.ptr = getelementptr inbounds i8, ptr addrspace(1) %overlap.coerce, i64 4
  %2 = atomicrmw umax ptr addrspace(1) %add.ptr, i32 %add syncscope("device-one-as") monotonic, align 4, !argrelate !31
  %add.ptr8 = getelementptr inbounds i8, ptr addrspace(1) %overlap.coerce, i64 8
  %3 = atomicrmw add ptr addrspace(1) %add.ptr8, i32 1 syncscope("device-one-as") monotonic, align 4, !argrelate !31
  br label %if.end

if.end:                                           ; preds = %if.end.i27, %if.then
  fence syncscope("block") release
  tail call void @llvm.mxc.barrier()
  fence syncscope("block") acquire
  br label %if.end10

if.end10:                                         ; preds = %if.end, %entry
  %4 = tail call noundef range(i32 0, 2147483647) i32 @llvm.mxc.block.id.x(), !range !15
  %mul.i = mul i32 %4, %per_cta
  %cmp2.i50.not = icmp eq i32 %repeats, 0
  br i1 %cmp2.i50.not, label %if.end10.for.cond34.i.preheader_crit_edge, label %for.cond6.i.preheader.lr.ph

if.end10.for.cond34.i.preheader_crit_edge:        ; preds = %if.end10
  %.pre = tail call noundef range(i32 0, 1024) i32 @llvm.mxc.thread.id.x(), !range !26
  br label %for.cond34.i.preheader

for.cond6.i.preheader.lr.ph:                      ; preds = %if.end10
  %cmp7.i48.not = icmp eq i32 %per_cta, 0
  %5 = tail call range(i32 0, 1024) i32 @llvm.mxc.thread.id.x(), !range !26
  br i1 %cmp7.i48.not, label %for.cond34.i.preheader, label %for.cond6.i.preheader.us

for.cond6.i.preheader.us:                         ; preds = %for.cond6.i.preheader.lr.ph, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us
  %last.i.sroa.95.0 = phi <4 x i32> [ %last.i.sroa.95.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.92.0 = phi <4 x i32> [ %last.i.sroa.92.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.89.0 = phi <4 x i32> [ %last.i.sroa.89.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.86.0 = phi <4 x i32> [ %last.i.sroa.86.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.83.0 = phi <4 x i32> [ %last.i.sroa.83.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.80.0 = phi <4 x i32> [ %last.i.sroa.80.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.77.0 = phi <4 x i32> [ %last.i.sroa.77.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.74.0 = phi <4 x i32> [ %last.i.sroa.74.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.71.0 = phi <4 x i32> [ %last.i.sroa.71.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.68.0 = phi <4 x i32> [ %last.i.sroa.68.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.65.0 = phi <4 x i32> [ %last.i.sroa.65.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.62.0 = phi <4 x i32> [ %last.i.sroa.62.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.59.0 = phi <4 x i32> [ %last.i.sroa.59.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.56.0 = phi <4 x i32> [ %last.i.sroa.56.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.53.0 = phi <4 x i32> [ %last.i.sroa.53.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.50.0 = phi <4 x i32> [ %last.i.sroa.50.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.47.0 = phi <4 x i32> [ %last.i.sroa.47.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.44.0 = phi <4 x i32> [ %last.i.sroa.44.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.41.0 = phi <4 x i32> [ %last.i.sroa.41.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.38.0 = phi <4 x i32> [ %last.i.sroa.38.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.35.0 = phi <4 x i32> [ %last.i.sroa.35.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.32.0 = phi <4 x i32> [ %last.i.sroa.32.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.29.0 = phi <4 x i32> [ %last.i.sroa.29.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.26.0 = phi <4 x i32> [ %last.i.sroa.26.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.23.0 = phi <4 x i32> [ %last.i.sroa.23.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.20.0 = phi <4 x i32> [ %last.i.sroa.20.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.17.0 = phi <4 x i32> [ %last.i.sroa.17.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.14.0 = phi <4 x i32> [ %last.i.sroa.14.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.11.0 = phi <4 x i32> [ %last.i.sroa.11.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.8.0 = phi <4 x i32> [ %last.i.sroa.8.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.5.0 = phi <4 x i32> [ %last.i.sroa.5.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %last.i.sroa.0.0 = phi <4 x i32> [ %last.i.sroa.0.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ]
  %r.0.i51.us = phi i32 [ %inc31.i.us, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ], [ 0, %for.cond6.i.preheader.lr.ph ]
  br label %for.cond11.i.preheader.us

if.then.i.us:                                     ; preds = %for.cond11.i.preheader.us
  %add19.i.us = add i32 %add.i.us, %mul.i
  %idxprom20.i.us = zext i32 %add19.i.us to i64
  %arrayidx21.i.us = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us
  %6 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us, align 16, !tbaa !27
  br label %if.end.i.us

if.end.i.us:                                      ; preds = %if.then.i.us, %for.cond11.i.preheader.us
  %last.i.sroa.0.1 = phi <4 x i32> [ %6, %if.then.i.us ], [ %last.i.sroa.0.2, %for.cond11.i.preheader.us ]
  %add17.i.us.1 = add nuw nsw i32 %add.i.us, 256
  %cmp18.i.us.1 = icmp ult i32 %add17.i.us.1, %per_cta
  br i1 %cmp18.i.us.1, label %if.then.i.us.1, label %if.end.i.us.1

if.then.i.us.1:                                   ; preds = %if.end.i.us
  %add19.i.us.1 = add i32 %add17.i.us.1, %mul.i
  %idxprom20.i.us.1 = zext i32 %add19.i.us.1 to i64
  %arrayidx21.i.us.1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.1
  %7 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.1, align 16, !tbaa !27
  br label %if.end.i.us.1

if.end.i.us.1:                                    ; preds = %if.then.i.us.1, %if.end.i.us
  %last.i.sroa.5.1 = phi <4 x i32> [ %7, %if.then.i.us.1 ], [ %last.i.sroa.5.2, %if.end.i.us ]
  %add17.i.us.2 = add nuw nsw i32 %add.i.us, 512
  %cmp18.i.us.2 = icmp ult i32 %add17.i.us.2, %per_cta
  br i1 %cmp18.i.us.2, label %if.then.i.us.2, label %if.end.i.us.2

if.then.i.us.2:                                   ; preds = %if.end.i.us.1
  %add19.i.us.2 = add i32 %add17.i.us.2, %mul.i
  %idxprom20.i.us.2 = zext i32 %add19.i.us.2 to i64
  %arrayidx21.i.us.2 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.2
  %8 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.2, align 16, !tbaa !27
  br label %if.end.i.us.2

if.end.i.us.2:                                    ; preds = %if.then.i.us.2, %if.end.i.us.1
  %last.i.sroa.8.1 = phi <4 x i32> [ %8, %if.then.i.us.2 ], [ %last.i.sroa.8.2, %if.end.i.us.1 ]
  %add17.i.us.3 = add nuw nsw i32 %add.i.us, 768
  %cmp18.i.us.3 = icmp ult i32 %add17.i.us.3, %per_cta
  br i1 %cmp18.i.us.3, label %if.then.i.us.3, label %if.end.i.us.3

if.then.i.us.3:                                   ; preds = %if.end.i.us.2
  %add19.i.us.3 = add i32 %add17.i.us.3, %mul.i
  %idxprom20.i.us.3 = zext i32 %add19.i.us.3 to i64
  %arrayidx21.i.us.3 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.3
  %9 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.3, align 16, !tbaa !27
  br label %if.end.i.us.3

if.end.i.us.3:                                    ; preds = %if.then.i.us.3, %if.end.i.us.2
  %last.i.sroa.11.1 = phi <4 x i32> [ %9, %if.then.i.us.3 ], [ %last.i.sroa.11.2, %if.end.i.us.2 ]
  %add17.i.us.4 = or disjoint i32 %add.i.us, 1024
  %cmp18.i.us.4 = icmp ult i32 %add17.i.us.4, %per_cta
  br i1 %cmp18.i.us.4, label %if.then.i.us.4, label %if.end.i.us.4

if.then.i.us.4:                                   ; preds = %if.end.i.us.3
  %add19.i.us.4 = add i32 %add17.i.us.4, %mul.i
  %idxprom20.i.us.4 = zext i32 %add19.i.us.4 to i64
  %arrayidx21.i.us.4 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.4
  %10 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.4, align 16, !tbaa !27
  br label %if.end.i.us.4

if.end.i.us.4:                                    ; preds = %if.then.i.us.4, %if.end.i.us.3
  %last.i.sroa.14.1 = phi <4 x i32> [ %10, %if.then.i.us.4 ], [ %last.i.sroa.14.2, %if.end.i.us.3 ]
  %add17.i.us.5 = add nuw nsw i32 %add.i.us, 1280
  %cmp18.i.us.5 = icmp ult i32 %add17.i.us.5, %per_cta
  br i1 %cmp18.i.us.5, label %if.then.i.us.5, label %if.end.i.us.5

if.then.i.us.5:                                   ; preds = %if.end.i.us.4
  %add19.i.us.5 = add i32 %add17.i.us.5, %mul.i
  %idxprom20.i.us.5 = zext i32 %add19.i.us.5 to i64
  %arrayidx21.i.us.5 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.5
  %11 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.5, align 16, !tbaa !27
  br label %if.end.i.us.5

if.end.i.us.5:                                    ; preds = %if.then.i.us.5, %if.end.i.us.4
  %last.i.sroa.17.1 = phi <4 x i32> [ %11, %if.then.i.us.5 ], [ %last.i.sroa.17.2, %if.end.i.us.4 ]
  %add17.i.us.6 = add nuw nsw i32 %add.i.us, 1536
  %cmp18.i.us.6 = icmp ult i32 %add17.i.us.6, %per_cta
  br i1 %cmp18.i.us.6, label %if.then.i.us.6, label %if.end.i.us.6

if.then.i.us.6:                                   ; preds = %if.end.i.us.5
  %add19.i.us.6 = add i32 %add17.i.us.6, %mul.i
  %idxprom20.i.us.6 = zext i32 %add19.i.us.6 to i64
  %arrayidx21.i.us.6 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.6
  %12 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.6, align 16, !tbaa !27
  br label %if.end.i.us.6

if.end.i.us.6:                                    ; preds = %if.then.i.us.6, %if.end.i.us.5
  %last.i.sroa.20.1 = phi <4 x i32> [ %12, %if.then.i.us.6 ], [ %last.i.sroa.20.2, %if.end.i.us.5 ]
  %add17.i.us.7 = add nuw nsw i32 %add.i.us, 1792
  %cmp18.i.us.7 = icmp ult i32 %add17.i.us.7, %per_cta
  br i1 %cmp18.i.us.7, label %if.then.i.us.7, label %if.end.i.us.7

if.then.i.us.7:                                   ; preds = %if.end.i.us.6
  %add19.i.us.7 = add i32 %add17.i.us.7, %mul.i
  %idxprom20.i.us.7 = zext i32 %add19.i.us.7 to i64
  %arrayidx21.i.us.7 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.7
  %13 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.7, align 16, !tbaa !27
  br label %if.end.i.us.7

if.end.i.us.7:                                    ; preds = %if.then.i.us.7, %if.end.i.us.6
  %last.i.sroa.23.1 = phi <4 x i32> [ %13, %if.then.i.us.7 ], [ %last.i.sroa.23.2, %if.end.i.us.6 ]
  %add17.i.us.8 = or disjoint i32 %add.i.us, 2048
  %cmp18.i.us.8 = icmp ult i32 %add17.i.us.8, %per_cta
  br i1 %cmp18.i.us.8, label %if.then.i.us.8, label %if.end.i.us.8

if.then.i.us.8:                                   ; preds = %if.end.i.us.7
  %add19.i.us.8 = add i32 %add17.i.us.8, %mul.i
  %idxprom20.i.us.8 = zext i32 %add19.i.us.8 to i64
  %arrayidx21.i.us.8 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.8
  %14 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.8, align 16, !tbaa !27
  br label %if.end.i.us.8

if.end.i.us.8:                                    ; preds = %if.then.i.us.8, %if.end.i.us.7
  %last.i.sroa.26.1 = phi <4 x i32> [ %14, %if.then.i.us.8 ], [ %last.i.sroa.26.2, %if.end.i.us.7 ]
  %add17.i.us.9 = add nuw nsw i32 %add.i.us, 2304
  %cmp18.i.us.9 = icmp ult i32 %add17.i.us.9, %per_cta
  br i1 %cmp18.i.us.9, label %if.then.i.us.9, label %if.end.i.us.9

if.then.i.us.9:                                   ; preds = %if.end.i.us.8
  %add19.i.us.9 = add i32 %add17.i.us.9, %mul.i
  %idxprom20.i.us.9 = zext i32 %add19.i.us.9 to i64
  %arrayidx21.i.us.9 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.9
  %15 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.9, align 16, !tbaa !27
  br label %if.end.i.us.9

if.end.i.us.9:                                    ; preds = %if.then.i.us.9, %if.end.i.us.8
  %last.i.sroa.29.1 = phi <4 x i32> [ %15, %if.then.i.us.9 ], [ %last.i.sroa.29.2, %if.end.i.us.8 ]
  %add17.i.us.10 = add nuw nsw i32 %add.i.us, 2560
  %cmp18.i.us.10 = icmp ult i32 %add17.i.us.10, %per_cta
  br i1 %cmp18.i.us.10, label %if.then.i.us.10, label %if.end.i.us.10

if.then.i.us.10:                                  ; preds = %if.end.i.us.9
  %add19.i.us.10 = add i32 %add17.i.us.10, %mul.i
  %idxprom20.i.us.10 = zext i32 %add19.i.us.10 to i64
  %arrayidx21.i.us.10 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.10
  %16 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.10, align 16, !tbaa !27
  br label %if.end.i.us.10

if.end.i.us.10:                                   ; preds = %if.then.i.us.10, %if.end.i.us.9
  %last.i.sroa.32.1 = phi <4 x i32> [ %16, %if.then.i.us.10 ], [ %last.i.sroa.32.2, %if.end.i.us.9 ]
  %add17.i.us.11 = add nuw nsw i32 %add.i.us, 2816
  %cmp18.i.us.11 = icmp ult i32 %add17.i.us.11, %per_cta
  br i1 %cmp18.i.us.11, label %if.then.i.us.11, label %if.end.i.us.11

if.then.i.us.11:                                  ; preds = %if.end.i.us.10
  %add19.i.us.11 = add i32 %add17.i.us.11, %mul.i
  %idxprom20.i.us.11 = zext i32 %add19.i.us.11 to i64
  %arrayidx21.i.us.11 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.11
  %17 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.11, align 16, !tbaa !27
  br label %if.end.i.us.11

if.end.i.us.11:                                   ; preds = %if.then.i.us.11, %if.end.i.us.10
  %last.i.sroa.35.1 = phi <4 x i32> [ %17, %if.then.i.us.11 ], [ %last.i.sroa.35.2, %if.end.i.us.10 ]
  %add17.i.us.12 = or disjoint i32 %add.i.us, 3072
  %cmp18.i.us.12 = icmp ult i32 %add17.i.us.12, %per_cta
  br i1 %cmp18.i.us.12, label %if.then.i.us.12, label %if.end.i.us.12

if.then.i.us.12:                                  ; preds = %if.end.i.us.11
  %add19.i.us.12 = add i32 %add17.i.us.12, %mul.i
  %idxprom20.i.us.12 = zext i32 %add19.i.us.12 to i64
  %arrayidx21.i.us.12 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.12
  %18 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.12, align 16, !tbaa !27
  br label %if.end.i.us.12

if.end.i.us.12:                                   ; preds = %if.then.i.us.12, %if.end.i.us.11
  %last.i.sroa.38.1 = phi <4 x i32> [ %18, %if.then.i.us.12 ], [ %last.i.sroa.38.2, %if.end.i.us.11 ]
  %add17.i.us.13 = add nuw nsw i32 %add.i.us, 3328
  %cmp18.i.us.13 = icmp ult i32 %add17.i.us.13, %per_cta
  br i1 %cmp18.i.us.13, label %if.then.i.us.13, label %if.end.i.us.13

if.then.i.us.13:                                  ; preds = %if.end.i.us.12
  %add19.i.us.13 = add i32 %add17.i.us.13, %mul.i
  %idxprom20.i.us.13 = zext i32 %add19.i.us.13 to i64
  %arrayidx21.i.us.13 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.13
  %19 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.13, align 16, !tbaa !27
  br label %if.end.i.us.13

if.end.i.us.13:                                   ; preds = %if.then.i.us.13, %if.end.i.us.12
  %last.i.sroa.41.1 = phi <4 x i32> [ %19, %if.then.i.us.13 ], [ %last.i.sroa.41.2, %if.end.i.us.12 ]
  %add17.i.us.14 = add nuw nsw i32 %add.i.us, 3584
  %cmp18.i.us.14 = icmp ult i32 %add17.i.us.14, %per_cta
  br i1 %cmp18.i.us.14, label %if.then.i.us.14, label %if.end.i.us.14

if.then.i.us.14:                                  ; preds = %if.end.i.us.13
  %add19.i.us.14 = add i32 %add17.i.us.14, %mul.i
  %idxprom20.i.us.14 = zext i32 %add19.i.us.14 to i64
  %arrayidx21.i.us.14 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.14
  %20 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.14, align 16, !tbaa !27
  br label %if.end.i.us.14

if.end.i.us.14:                                   ; preds = %if.then.i.us.14, %if.end.i.us.13
  %last.i.sroa.44.1 = phi <4 x i32> [ %20, %if.then.i.us.14 ], [ %last.i.sroa.44.2, %if.end.i.us.13 ]
  %add17.i.us.15 = add nuw nsw i32 %add.i.us, 3840
  %cmp18.i.us.15 = icmp ult i32 %add17.i.us.15, %per_cta
  br i1 %cmp18.i.us.15, label %if.then.i.us.15, label %if.end.i.us.15

if.then.i.us.15:                                  ; preds = %if.end.i.us.14
  %add19.i.us.15 = add i32 %add17.i.us.15, %mul.i
  %idxprom20.i.us.15 = zext i32 %add19.i.us.15 to i64
  %arrayidx21.i.us.15 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.15
  %21 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.15, align 16, !tbaa !27
  br label %if.end.i.us.15

if.end.i.us.15:                                   ; preds = %if.then.i.us.15, %if.end.i.us.14
  %last.i.sroa.47.1 = phi <4 x i32> [ %21, %if.then.i.us.15 ], [ %last.i.sroa.47.2, %if.end.i.us.14 ]
  %add17.i.us.16 = or disjoint i32 %add.i.us, 4096
  %cmp18.i.us.16 = icmp ult i32 %add17.i.us.16, %per_cta
  br i1 %cmp18.i.us.16, label %if.then.i.us.16, label %if.end.i.us.16

if.then.i.us.16:                                  ; preds = %if.end.i.us.15
  %add19.i.us.16 = add i32 %add17.i.us.16, %mul.i
  %idxprom20.i.us.16 = zext i32 %add19.i.us.16 to i64
  %arrayidx21.i.us.16 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.16
  %22 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.16, align 16, !tbaa !27
  br label %if.end.i.us.16

if.end.i.us.16:                                   ; preds = %if.then.i.us.16, %if.end.i.us.15
  %last.i.sroa.50.1 = phi <4 x i32> [ %22, %if.then.i.us.16 ], [ %last.i.sroa.50.2, %if.end.i.us.15 ]
  %add17.i.us.17 = add nuw nsw i32 %add.i.us, 4352
  %cmp18.i.us.17 = icmp ult i32 %add17.i.us.17, %per_cta
  br i1 %cmp18.i.us.17, label %if.then.i.us.17, label %if.end.i.us.17

if.then.i.us.17:                                  ; preds = %if.end.i.us.16
  %add19.i.us.17 = add i32 %add17.i.us.17, %mul.i
  %idxprom20.i.us.17 = zext i32 %add19.i.us.17 to i64
  %arrayidx21.i.us.17 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.17
  %23 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.17, align 16, !tbaa !27
  br label %if.end.i.us.17

if.end.i.us.17:                                   ; preds = %if.then.i.us.17, %if.end.i.us.16
  %last.i.sroa.53.1 = phi <4 x i32> [ %23, %if.then.i.us.17 ], [ %last.i.sroa.53.2, %if.end.i.us.16 ]
  %add17.i.us.18 = add nuw nsw i32 %add.i.us, 4608
  %cmp18.i.us.18 = icmp ult i32 %add17.i.us.18, %per_cta
  br i1 %cmp18.i.us.18, label %if.then.i.us.18, label %if.end.i.us.18

if.then.i.us.18:                                  ; preds = %if.end.i.us.17
  %add19.i.us.18 = add i32 %add17.i.us.18, %mul.i
  %idxprom20.i.us.18 = zext i32 %add19.i.us.18 to i64
  %arrayidx21.i.us.18 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.18
  %24 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.18, align 16, !tbaa !27
  br label %if.end.i.us.18

if.end.i.us.18:                                   ; preds = %if.then.i.us.18, %if.end.i.us.17
  %last.i.sroa.56.1 = phi <4 x i32> [ %24, %if.then.i.us.18 ], [ %last.i.sroa.56.2, %if.end.i.us.17 ]
  %add17.i.us.19 = add nuw nsw i32 %add.i.us, 4864
  %cmp18.i.us.19 = icmp ult i32 %add17.i.us.19, %per_cta
  br i1 %cmp18.i.us.19, label %if.then.i.us.19, label %if.end.i.us.19

if.then.i.us.19:                                  ; preds = %if.end.i.us.18
  %add19.i.us.19 = add i32 %add17.i.us.19, %mul.i
  %idxprom20.i.us.19 = zext i32 %add19.i.us.19 to i64
  %arrayidx21.i.us.19 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.19
  %25 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.19, align 16, !tbaa !27
  br label %if.end.i.us.19

if.end.i.us.19:                                   ; preds = %if.then.i.us.19, %if.end.i.us.18
  %last.i.sroa.59.1 = phi <4 x i32> [ %25, %if.then.i.us.19 ], [ %last.i.sroa.59.2, %if.end.i.us.18 ]
  %add17.i.us.20 = or disjoint i32 %add.i.us, 5120
  %cmp18.i.us.20 = icmp ult i32 %add17.i.us.20, %per_cta
  br i1 %cmp18.i.us.20, label %if.then.i.us.20, label %if.end.i.us.20

if.then.i.us.20:                                  ; preds = %if.end.i.us.19
  %add19.i.us.20 = add i32 %add17.i.us.20, %mul.i
  %idxprom20.i.us.20 = zext i32 %add19.i.us.20 to i64
  %arrayidx21.i.us.20 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.20
  %26 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.20, align 16, !tbaa !27
  br label %if.end.i.us.20

if.end.i.us.20:                                   ; preds = %if.then.i.us.20, %if.end.i.us.19
  %last.i.sroa.62.1 = phi <4 x i32> [ %26, %if.then.i.us.20 ], [ %last.i.sroa.62.2, %if.end.i.us.19 ]
  %add17.i.us.21 = add nuw nsw i32 %add.i.us, 5376
  %cmp18.i.us.21 = icmp ult i32 %add17.i.us.21, %per_cta
  br i1 %cmp18.i.us.21, label %if.then.i.us.21, label %if.end.i.us.21

if.then.i.us.21:                                  ; preds = %if.end.i.us.20
  %add19.i.us.21 = add i32 %add17.i.us.21, %mul.i
  %idxprom20.i.us.21 = zext i32 %add19.i.us.21 to i64
  %arrayidx21.i.us.21 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.21
  %27 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.21, align 16, !tbaa !27
  br label %if.end.i.us.21

if.end.i.us.21:                                   ; preds = %if.then.i.us.21, %if.end.i.us.20
  %last.i.sroa.65.1 = phi <4 x i32> [ %27, %if.then.i.us.21 ], [ %last.i.sroa.65.2, %if.end.i.us.20 ]
  %add17.i.us.22 = add nuw nsw i32 %add.i.us, 5632
  %cmp18.i.us.22 = icmp ult i32 %add17.i.us.22, %per_cta
  br i1 %cmp18.i.us.22, label %if.then.i.us.22, label %if.end.i.us.22

if.then.i.us.22:                                  ; preds = %if.end.i.us.21
  %add19.i.us.22 = add i32 %add17.i.us.22, %mul.i
  %idxprom20.i.us.22 = zext i32 %add19.i.us.22 to i64
  %arrayidx21.i.us.22 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.22
  %28 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.22, align 16, !tbaa !27
  br label %if.end.i.us.22

if.end.i.us.22:                                   ; preds = %if.then.i.us.22, %if.end.i.us.21
  %last.i.sroa.68.1 = phi <4 x i32> [ %28, %if.then.i.us.22 ], [ %last.i.sroa.68.2, %if.end.i.us.21 ]
  %add17.i.us.23 = add nuw nsw i32 %add.i.us, 5888
  %cmp18.i.us.23 = icmp ult i32 %add17.i.us.23, %per_cta
  br i1 %cmp18.i.us.23, label %if.then.i.us.23, label %if.end.i.us.23

if.then.i.us.23:                                  ; preds = %if.end.i.us.22
  %add19.i.us.23 = add i32 %add17.i.us.23, %mul.i
  %idxprom20.i.us.23 = zext i32 %add19.i.us.23 to i64
  %arrayidx21.i.us.23 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.23
  %29 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.23, align 16, !tbaa !27
  br label %if.end.i.us.23

if.end.i.us.23:                                   ; preds = %if.then.i.us.23, %if.end.i.us.22
  %last.i.sroa.71.1 = phi <4 x i32> [ %29, %if.then.i.us.23 ], [ %last.i.sroa.71.2, %if.end.i.us.22 ]
  %add17.i.us.24 = or disjoint i32 %add.i.us, 6144
  %cmp18.i.us.24 = icmp ult i32 %add17.i.us.24, %per_cta
  br i1 %cmp18.i.us.24, label %if.then.i.us.24, label %if.end.i.us.24

if.then.i.us.24:                                  ; preds = %if.end.i.us.23
  %add19.i.us.24 = add i32 %add17.i.us.24, %mul.i
  %idxprom20.i.us.24 = zext i32 %add19.i.us.24 to i64
  %arrayidx21.i.us.24 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.24
  %30 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.24, align 16, !tbaa !27
  br label %if.end.i.us.24

if.end.i.us.24:                                   ; preds = %if.then.i.us.24, %if.end.i.us.23
  %last.i.sroa.74.1 = phi <4 x i32> [ %30, %if.then.i.us.24 ], [ %last.i.sroa.74.2, %if.end.i.us.23 ]
  %add17.i.us.25 = add nuw nsw i32 %add.i.us, 6400
  %cmp18.i.us.25 = icmp ult i32 %add17.i.us.25, %per_cta
  br i1 %cmp18.i.us.25, label %if.then.i.us.25, label %if.end.i.us.25

if.then.i.us.25:                                  ; preds = %if.end.i.us.24
  %add19.i.us.25 = add i32 %add17.i.us.25, %mul.i
  %idxprom20.i.us.25 = zext i32 %add19.i.us.25 to i64
  %arrayidx21.i.us.25 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.25
  %31 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.25, align 16, !tbaa !27
  br label %if.end.i.us.25

if.end.i.us.25:                                   ; preds = %if.then.i.us.25, %if.end.i.us.24
  %last.i.sroa.77.1 = phi <4 x i32> [ %31, %if.then.i.us.25 ], [ %last.i.sroa.77.2, %if.end.i.us.24 ]
  %add17.i.us.26 = add nuw nsw i32 %add.i.us, 6656
  %cmp18.i.us.26 = icmp ult i32 %add17.i.us.26, %per_cta
  br i1 %cmp18.i.us.26, label %if.then.i.us.26, label %if.end.i.us.26

if.then.i.us.26:                                  ; preds = %if.end.i.us.25
  %add19.i.us.26 = add i32 %add17.i.us.26, %mul.i
  %idxprom20.i.us.26 = zext i32 %add19.i.us.26 to i64
  %arrayidx21.i.us.26 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.26
  %32 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.26, align 16, !tbaa !27
  br label %if.end.i.us.26

if.end.i.us.26:                                   ; preds = %if.then.i.us.26, %if.end.i.us.25
  %last.i.sroa.80.1 = phi <4 x i32> [ %32, %if.then.i.us.26 ], [ %last.i.sroa.80.2, %if.end.i.us.25 ]
  %add17.i.us.27 = add nuw nsw i32 %add.i.us, 6912
  %cmp18.i.us.27 = icmp ult i32 %add17.i.us.27, %per_cta
  br i1 %cmp18.i.us.27, label %if.then.i.us.27, label %if.end.i.us.27

if.then.i.us.27:                                  ; preds = %if.end.i.us.26
  %add19.i.us.27 = add i32 %add17.i.us.27, %mul.i
  %idxprom20.i.us.27 = zext i32 %add19.i.us.27 to i64
  %arrayidx21.i.us.27 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.27
  %33 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.27, align 16, !tbaa !27
  br label %if.end.i.us.27

if.end.i.us.27:                                   ; preds = %if.then.i.us.27, %if.end.i.us.26
  %last.i.sroa.83.1 = phi <4 x i32> [ %33, %if.then.i.us.27 ], [ %last.i.sroa.83.2, %if.end.i.us.26 ]
  %add17.i.us.28 = or disjoint i32 %add.i.us, 7168
  %cmp18.i.us.28 = icmp ult i32 %add17.i.us.28, %per_cta
  br i1 %cmp18.i.us.28, label %if.then.i.us.28, label %if.end.i.us.28

if.then.i.us.28:                                  ; preds = %if.end.i.us.27
  %add19.i.us.28 = add i32 %add17.i.us.28, %mul.i
  %idxprom20.i.us.28 = zext i32 %add19.i.us.28 to i64
  %arrayidx21.i.us.28 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.28
  %34 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.28, align 16, !tbaa !27
  br label %if.end.i.us.28

if.end.i.us.28:                                   ; preds = %if.then.i.us.28, %if.end.i.us.27
  %last.i.sroa.86.1 = phi <4 x i32> [ %34, %if.then.i.us.28 ], [ %last.i.sroa.86.2, %if.end.i.us.27 ]
  %add17.i.us.29 = add i32 %add.i.us, 7424
  %cmp18.i.us.29 = icmp ult i32 %add17.i.us.29, %per_cta
  br i1 %cmp18.i.us.29, label %if.then.i.us.29, label %if.end.i.us.29

if.then.i.us.29:                                  ; preds = %if.end.i.us.28
  %add19.i.us.29 = add i32 %add17.i.us.29, %mul.i
  %idxprom20.i.us.29 = zext i32 %add19.i.us.29 to i64
  %arrayidx21.i.us.29 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.29
  %35 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.29, align 16, !tbaa !27
  br label %if.end.i.us.29

if.end.i.us.29:                                   ; preds = %if.then.i.us.29, %if.end.i.us.28
  %last.i.sroa.89.1 = phi <4 x i32> [ %35, %if.then.i.us.29 ], [ %last.i.sroa.89.2, %if.end.i.us.28 ]
  %add17.i.us.30 = add i32 %add.i.us, 7680
  %cmp18.i.us.30 = icmp ult i32 %add17.i.us.30, %per_cta
  br i1 %cmp18.i.us.30, label %if.then.i.us.30, label %if.end.i.us.30

if.then.i.us.30:                                  ; preds = %if.end.i.us.29
  %add19.i.us.30 = add i32 %add17.i.us.30, %mul.i
  %idxprom20.i.us.30 = zext i32 %add19.i.us.30 to i64
  %arrayidx21.i.us.30 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.30
  %36 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.30, align 16, !tbaa !27
  br label %if.end.i.us.30

if.end.i.us.30:                                   ; preds = %if.then.i.us.30, %if.end.i.us.29
  %last.i.sroa.92.1 = phi <4 x i32> [ %36, %if.then.i.us.30 ], [ %last.i.sroa.92.2, %if.end.i.us.29 ]
  %add17.i.us.31 = add i32 %add.i.us, 7936
  %cmp18.i.us.31 = icmp ult i32 %add17.i.us.31, %per_cta
  br i1 %cmp18.i.us.31, label %if.then.i.us.31, label %if.end.i.us.31

if.then.i.us.31:                                  ; preds = %if.end.i.us.30
  %add19.i.us.31 = add i32 %add17.i.us.31, %mul.i
  %idxprom20.i.us.31 = zext i32 %add19.i.us.31 to i64
  %arrayidx21.i.us.31 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %input.coerce, i64 %idxprom20.i.us.31
  %37 = load volatile <4 x i32>, ptr addrspace(1) %arrayidx21.i.us.31, align 16, !tbaa !27
  br label %if.end.i.us.31

if.end.i.us.31:                                   ; preds = %if.then.i.us.31, %if.end.i.us.30
  %last.i.sroa.95.1 = phi <4 x i32> [ %37, %if.then.i.us.31 ], [ %last.i.sroa.95.2, %if.end.i.us.30 ]
  %add28.i.us = add i32 %base.0.i49.us, 8192
  %cmp7.i.us = icmp ult i32 %add28.i.us, %per_cta
  br i1 %cmp7.i.us, label %for.cond11.i.preheader.us, label %for.cond6.i.for.cond.cleanup8.i_crit_edge.us, !llvm.loop !48

for.cond11.i.preheader.us:                        ; preds = %for.cond6.i.preheader.us, %if.end.i.us.31
  %last.i.sroa.95.2 = phi <4 x i32> [ %last.i.sroa.95.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.95.1, %if.end.i.us.31 ]
  %last.i.sroa.92.2 = phi <4 x i32> [ %last.i.sroa.92.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.92.1, %if.end.i.us.31 ]
  %last.i.sroa.89.2 = phi <4 x i32> [ %last.i.sroa.89.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.89.1, %if.end.i.us.31 ]
  %last.i.sroa.86.2 = phi <4 x i32> [ %last.i.sroa.86.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.86.1, %if.end.i.us.31 ]
  %last.i.sroa.83.2 = phi <4 x i32> [ %last.i.sroa.83.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.83.1, %if.end.i.us.31 ]
  %last.i.sroa.80.2 = phi <4 x i32> [ %last.i.sroa.80.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.80.1, %if.end.i.us.31 ]
  %last.i.sroa.77.2 = phi <4 x i32> [ %last.i.sroa.77.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.77.1, %if.end.i.us.31 ]
  %last.i.sroa.74.2 = phi <4 x i32> [ %last.i.sroa.74.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.74.1, %if.end.i.us.31 ]
  %last.i.sroa.71.2 = phi <4 x i32> [ %last.i.sroa.71.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.71.1, %if.end.i.us.31 ]
  %last.i.sroa.68.2 = phi <4 x i32> [ %last.i.sroa.68.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.68.1, %if.end.i.us.31 ]
  %last.i.sroa.65.2 = phi <4 x i32> [ %last.i.sroa.65.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.65.1, %if.end.i.us.31 ]
  %last.i.sroa.62.2 = phi <4 x i32> [ %last.i.sroa.62.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.62.1, %if.end.i.us.31 ]
  %last.i.sroa.59.2 = phi <4 x i32> [ %last.i.sroa.59.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.59.1, %if.end.i.us.31 ]
  %last.i.sroa.56.2 = phi <4 x i32> [ %last.i.sroa.56.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.56.1, %if.end.i.us.31 ]
  %last.i.sroa.53.2 = phi <4 x i32> [ %last.i.sroa.53.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.53.1, %if.end.i.us.31 ]
  %last.i.sroa.50.2 = phi <4 x i32> [ %last.i.sroa.50.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.50.1, %if.end.i.us.31 ]
  %last.i.sroa.47.2 = phi <4 x i32> [ %last.i.sroa.47.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.47.1, %if.end.i.us.31 ]
  %last.i.sroa.44.2 = phi <4 x i32> [ %last.i.sroa.44.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.44.1, %if.end.i.us.31 ]
  %last.i.sroa.41.2 = phi <4 x i32> [ %last.i.sroa.41.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.41.1, %if.end.i.us.31 ]
  %last.i.sroa.38.2 = phi <4 x i32> [ %last.i.sroa.38.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.38.1, %if.end.i.us.31 ]
  %last.i.sroa.35.2 = phi <4 x i32> [ %last.i.sroa.35.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.35.1, %if.end.i.us.31 ]
  %last.i.sroa.32.2 = phi <4 x i32> [ %last.i.sroa.32.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.32.1, %if.end.i.us.31 ]
  %last.i.sroa.29.2 = phi <4 x i32> [ %last.i.sroa.29.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.29.1, %if.end.i.us.31 ]
  %last.i.sroa.26.2 = phi <4 x i32> [ %last.i.sroa.26.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.26.1, %if.end.i.us.31 ]
  %last.i.sroa.23.2 = phi <4 x i32> [ %last.i.sroa.23.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.23.1, %if.end.i.us.31 ]
  %last.i.sroa.20.2 = phi <4 x i32> [ %last.i.sroa.20.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.20.1, %if.end.i.us.31 ]
  %last.i.sroa.17.2 = phi <4 x i32> [ %last.i.sroa.17.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.17.1, %if.end.i.us.31 ]
  %last.i.sroa.14.2 = phi <4 x i32> [ %last.i.sroa.14.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.14.1, %if.end.i.us.31 ]
  %last.i.sroa.11.2 = phi <4 x i32> [ %last.i.sroa.11.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.11.1, %if.end.i.us.31 ]
  %last.i.sroa.8.2 = phi <4 x i32> [ %last.i.sroa.8.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.8.1, %if.end.i.us.31 ]
  %last.i.sroa.5.2 = phi <4 x i32> [ %last.i.sroa.5.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.5.1, %if.end.i.us.31 ]
  %last.i.sroa.0.2 = phi <4 x i32> [ %last.i.sroa.0.0, %for.cond6.i.preheader.us ], [ %last.i.sroa.0.1, %if.end.i.us.31 ]
  %base.0.i49.us = phi i32 [ 0, %for.cond6.i.preheader.us ], [ %add28.i.us, %if.end.i.us.31 ]
  %add.i.us = or disjoint i32 %base.0.i49.us, %5
  %cmp18.i.us = icmp ult i32 %add.i.us, %per_cta
  br i1 %cmp18.i.us, label %if.then.i.us, label %if.end.i.us

for.cond6.i.for.cond.cleanup8.i_crit_edge.us:     ; preds = %if.end.i.us.31
  %inc31.i.us = add nuw i32 %r.0.i51.us, 1
  %exitcond.not = icmp eq i32 %inc31.i.us, %repeats
  br i1 %exitcond.not, label %for.cond34.i.preheader, label %for.cond6.i.preheader.us, !llvm.loop !49

for.cond34.i.preheader:                           ; preds = %for.cond6.i.for.cond.cleanup8.i_crit_edge.us, %for.cond6.i.preheader.lr.ph, %if.end10.for.cond34.i.preheader_crit_edge
  %.pre-phi = phi i32 [ %.pre, %if.end10.for.cond34.i.preheader_crit_edge ], [ %5, %for.cond6.i.preheader.lr.ph ], [ %5, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.95.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.95.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.92.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.92.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.89.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.89.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.86.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.86.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.83.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.83.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.80.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.80.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.77.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.77.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.74.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.74.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.71.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.71.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.68.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.68.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.65.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.65.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.62.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.62.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.59.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.59.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.56.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.56.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.53.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.53.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.50.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.50.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.47.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.47.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.44.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.44.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.41.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.41.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.38.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.38.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.35.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.35.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.32.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.32.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.29.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.29.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.26.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.26.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.23.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.23.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.20.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.20.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.17.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.17.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.14.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.14.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.11.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.11.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.8.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.8.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.5.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.5.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %last.i.sroa.0.3 = phi <4 x i32> [ zeroinitializer, %if.end10.for.cond34.i.preheader_crit_edge ], [ zeroinitializer, %for.cond6.i.preheader.lr.ph ], [ %last.i.sroa.0.1, %for.cond6.i.for.cond.cleanup8.i_crit_edge.us ]
  %xor.i.1 = xor <4 x i32> %last.i.sroa.5.3, %last.i.sroa.0.3
  %xor.i.2 = xor <4 x i32> %last.i.sroa.8.3, %xor.i.1
  %xor.i.3 = xor <4 x i32> %last.i.sroa.11.3, %xor.i.2
  %xor.i.4 = xor <4 x i32> %last.i.sroa.14.3, %xor.i.3
  %xor.i.5 = xor <4 x i32> %last.i.sroa.17.3, %xor.i.4
  %xor.i.6 = xor <4 x i32> %last.i.sroa.20.3, %xor.i.5
  %xor.i.7 = xor <4 x i32> %last.i.sroa.23.3, %xor.i.6
  %xor.i.8 = xor <4 x i32> %last.i.sroa.26.3, %xor.i.7
  %xor.i.9 = xor <4 x i32> %last.i.sroa.29.3, %xor.i.8
  %xor.i.10 = xor <4 x i32> %last.i.sroa.32.3, %xor.i.9
  %xor.i.11 = xor <4 x i32> %last.i.sroa.35.3, %xor.i.10
  %xor.i.12 = xor <4 x i32> %last.i.sroa.38.3, %xor.i.11
  %xor.i.13 = xor <4 x i32> %last.i.sroa.41.3, %xor.i.12
  %xor.i.14 = xor <4 x i32> %last.i.sroa.44.3, %xor.i.13
  %xor.i.15 = xor <4 x i32> %last.i.sroa.47.3, %xor.i.14
  %xor.i.16 = xor <4 x i32> %last.i.sroa.50.3, %xor.i.15
  %xor.i.17 = xor <4 x i32> %last.i.sroa.53.3, %xor.i.16
  %xor.i.18 = xor <4 x i32> %last.i.sroa.56.3, %xor.i.17
  %xor.i.19 = xor <4 x i32> %last.i.sroa.59.3, %xor.i.18
  %xor.i.20 = xor <4 x i32> %last.i.sroa.62.3, %xor.i.19
  %xor.i.21 = xor <4 x i32> %last.i.sroa.65.3, %xor.i.20
  %xor.i.22 = xor <4 x i32> %last.i.sroa.68.3, %xor.i.21
  %xor.i.23 = xor <4 x i32> %last.i.sroa.71.3, %xor.i.22
  %xor.i.24 = xor <4 x i32> %last.i.sroa.74.3, %xor.i.23
  %xor.i.25 = xor <4 x i32> %last.i.sroa.77.3, %xor.i.24
  %xor.i.26 = xor <4 x i32> %last.i.sroa.80.3, %xor.i.25
  %xor.i.27 = xor <4 x i32> %last.i.sroa.83.3, %xor.i.26
  %xor.i.28 = xor <4 x i32> %last.i.sroa.86.3, %xor.i.27
  %xor.i.29 = xor <4 x i32> %last.i.sroa.89.3, %xor.i.28
  %xor.i.30 = xor <4 x i32> %last.i.sroa.92.3, %xor.i.29
  %xor.i.31 = xor <4 x i32> %last.i.sroa.95.3, %xor.i.30
  %mul44.i = shl i32 %4, 8
  %add46.i = add i32 %mul44.i, %.pre-phi
  %idxprom47.i = zext i32 %add46.i to i64
  %arrayidx48.i = getelementptr inbounds <4 x i32>, ptr addrspace(1) %output.coerce, i64 %idxprom47.i
  store <4 x i32> %xor.i.31, ptr addrspace(1) %arrayidx48.i, align 16, !tbaa !27
  br i1 %cmp.not, label %if.end20, label %if.then12

if.then12:                                        ; preds = %for.cond34.i.preheader
  fence syncscope("block") release
  tail call void @llvm.mxc.barrier()
  fence syncscope("block") acquire
  %cmp14 = icmp eq i32 %.pre-phi, 0
  br i1 %cmp14, label %if.then15, label %if.end20

if.then15:                                        ; preds = %if.then12
  %add.ptr16 = getelementptr inbounds i8, ptr addrspace(1) %overlap.coerce, i64 12
  %38 = atomicrmw add ptr addrspace(1) %add.ptr16, i32 1 syncscope("device-one-as") monotonic, align 4, !argrelate !31
  %39 = atomicrmw sub ptr addrspace(1) %overlap.coerce, i32 1 syncscope("device-one-as") monotonic, align 4, !argrelate !31
  br label %if.end20

if.end20:                                         ; preds = %if.then12, %if.then15, %for.cond34.i.preheader
  ret void
}

; Function Attrs: mustprogress nofree nosync nounwind speculatable willreturn memory(none)
declare align 4 ptr addrspace(4) @llvm.mxc.implicitarg.ptr() #5

; Function Attrs: mustprogress nofree nosync nounwind speculatable willreturn memory(none)
declare i32 @llvm.mxc.block.id.z() #5

; Function Attrs: mustprogress nofree nosync nounwind speculatable willreturn memory(none)
declare i32 @llvm.mxc.block.id.y() #5

; Function Attrs: mustprogress nounwind willreturn
declare void @llvm.mxc.sleep(i32 immarg) #11

attributes #0 = { mustprogress noreturn nounwind "disable-promote-alloca-to-bsm"="true" "disable-promote-alloca-to-vector"="false" "enable-ldg-bsm-opt"="false" "fixed-function-abi"="true" "metaxgpu-bsm-direct-address"="true" "metaxgpu-inline-scope"="11" "metaxgpu-max-block-size"="512" "metaxgpu-new-streg-abi"="false" "metaxgpu-pk-fma"="false" "metaxgpu-resource-usage"="false" "metaxgpu-sched-select"="default" "metaxgpu-use-dim-intrinsic"="false" "no-trapping-math"="true" "scalarize-global-loads"="true" "shfl-combine"="true" "stack-protector-buffer-size"="8" "target-cpu"="xcore1000" "target-features"="+xcore1000" }
attributes #1 = { cold noreturn nounwind memory(inaccessiblemem: write) }
attributes #2 = { mustprogress nounwind "disable-promote-alloca-to-bsm"="true" "disable-promote-alloca-to-vector"="false" "enable-ldg-bsm-opt"="false" "fixed-function-abi"="true" "metaxgpu-bsm-direct-address"="true" "metaxgpu-inline-scope"="11" "metaxgpu-max-block-size"="512" "metaxgpu-new-streg-abi"="false" "metaxgpu-pk-fma"="false" "metaxgpu-resource-usage"="false" "metaxgpu-sched-select"="default" "metaxgpu-use-dim-intrinsic"="false" "no-trapping-math"="true" "scalarize-global-loads"="true" "shfl-combine"="true" "stack-protector-buffer-size"="8" "target-cpu"="xcore1000" "target-features"="+xcore1000" }
attributes #3 = { mustprogress nofree norecurse nosync nounwind memory(argmem: write) "disable-promote-alloca-to-bsm"="true" "disable-promote-alloca-to-vector"="false" "enable-ldg-bsm-opt"="false" "fixed-function-abi"="true" "metaxgpu-bsm-direct-address"="true" "metaxgpu-implicitarg-num-bytes"="80" "metaxgpu-inline-scope"="11" "metaxgpu-max-block-size"="512" "metaxgpu-new-streg-abi"="false" "metaxgpu-pk-fma"="false" "metaxgpu-resource-usage"="false" "metaxgpu-sched-select"="default" "metaxgpu-use-dim-intrinsic"="false" "no-trapping-math"="true" "scalarize-global-loads"="true" "shfl-combine"="true" "stack-protector-buffer-size"="8" "target-cpu"="xcore1000" "target-features"="+xcore1000" "uniform-work-group-size"="true" }
attributes #4 = { mustprogress nofree norecurse nounwind memory(argmem: readwrite, inaccessiblemem: readwrite) "disable-promote-alloca-to-bsm"="true" "disable-promote-alloca-to-vector"="false" "enable-ldg-bsm-opt"="false" "fixed-function-abi"="true" "metaxgpu-bsm-direct-address"="true" "metaxgpu-implicitarg-num-bytes"="80" "metaxgpu-inline-scope"="11" "metaxgpu-max-block-size"="512" "metaxgpu-new-streg-abi"="false" "metaxgpu-pk-fma"="false" "metaxgpu-resource-usage"="false" "metaxgpu-sched-select"="default" "metaxgpu-use-dim-intrinsic"="false" "no-trapping-math"="true" "scalarize-global-loads"="true" "shfl-combine"="true" "stack-protector-buffer-size"="8" "target-cpu"="xcore1000" "target-features"="+xcore1000" "uniform-work-group-size"="true" }
attributes #5 = { mustprogress nofree nosync nounwind speculatable willreturn memory(none) }
attributes #6 = { mustprogress nofree norecurse nounwind memory(argmem: readwrite, inaccessiblemem: readwrite) "disable-promote-alloca-to-bsm"="true" "disable-promote-alloca-to-vector"="false" "enable-ldg-bsm-opt"="false" "fixed-function-abi"="true" "metaxgpu-bsm-direct-address"="true" "metaxgpu-implicitarg-num-bytes"="80" "metaxgpu-inline-scope"="11" "metaxgpu-max-block-size"="128" "metaxgpu-new-streg-abi"="false" "metaxgpu-pk-fma"="false" "metaxgpu-resource-usage"="false" "metaxgpu-sched-select"="default" "metaxgpu-use-dim-intrinsic"="false" "no-trapping-math"="true" "scalarize-global-loads"="true" "shfl-combine"="true" "stack-protector-buffer-size"="8" "target-cpu"="xcore1000" "target-features"="+xcore1000" "uniform-work-group-size"="true" }
attributes #7 = { convergent mustprogress norecurse nounwind "disable-promote-alloca-to-bsm"="true" "disable-promote-alloca-to-vector"="false" "enable-ldg-bsm-opt"="false" "fixed-function-abi"="true" "metaxgpu-bsm-direct-address"="true" "metaxgpu-implicitarg-num-bytes"="80" "metaxgpu-inline-scope"="11" "metaxgpu-max-block-size"="128" "metaxgpu-new-streg-abi"="false" "metaxgpu-pk-fma"="false" "metaxgpu-resource-usage"="false" "metaxgpu-sched-select"="default" "metaxgpu-use-dim-intrinsic"="false" "no-trapping-math"="true" "scalarize-global-loads"="true" "shfl-combine"="true" "stack-protector-buffer-size"="8" "target-cpu"="xcore1000" "target-features"="+xcore1000" "uniform-work-group-size"="true" }
attributes #8 = { convergent mustprogress nounwind willreturn }
attributes #9 = { mustprogress nofree norecurse nounwind memory(argmem: readwrite, inaccessiblemem: readwrite) "disable-promote-alloca-to-bsm"="true" "disable-promote-alloca-to-vector"="false" "enable-ldg-bsm-opt"="false" "fixed-function-abi"="true" "metaxgpu-bsm-direct-address"="true" "metaxgpu-implicitarg-num-bytes"="80" "metaxgpu-inline-scope"="11" "metaxgpu-max-block-size"="256" "metaxgpu-new-streg-abi"="false" "metaxgpu-pk-fma"="false" "metaxgpu-resource-usage"="false" "metaxgpu-sched-select"="default" "metaxgpu-use-dim-intrinsic"="false" "no-trapping-math"="true" "scalarize-global-loads"="true" "shfl-combine"="true" "stack-protector-buffer-size"="8" "target-cpu"="xcore1000" "target-features"="+xcore1000" "uniform-work-group-size"="true" }
attributes #10 = { convergent mustprogress norecurse nounwind "disable-promote-alloca-to-bsm"="true" "disable-promote-alloca-to-vector"="false" "enable-ldg-bsm-opt"="false" "fixed-function-abi"="true" "metaxgpu-bsm-direct-address"="true" "metaxgpu-implicitarg-num-bytes"="80" "metaxgpu-inline-scope"="11" "metaxgpu-max-block-size"="256" "metaxgpu-new-streg-abi"="false" "metaxgpu-pk-fma"="false" "metaxgpu-resource-usage"="false" "metaxgpu-sched-select"="default" "metaxgpu-use-dim-intrinsic"="false" "no-trapping-math"="true" "scalarize-global-loads"="true" "shfl-combine"="true" "stack-protector-buffer-size"="8" "target-cpu"="xcore1000" "target-features"="+xcore1000" "uniform-work-group-size"="true" }
attributes #11 = { mustprogress nounwind willreturn }

!llvm.module.flags = !{!0, !1}

!0 = !{i32 1, !"wchar_size", i32 4}
!1 = !{i32 8, !"PIC Level", i32 1}
!2 = !{!3, !3, i64 0}
!3 = !{!"long", !4, i64 0}
!4 = !{!"omnipotent char", !5, i64 0}
!5 = !{!"Simple C++ TBAA"}
!6 = !{!7, !9, i64 16}
!7 = !{!"_ZTS21_DynamicParallMqlWrap", !8, i64 0, !8, i64 4, !8, i64 8, !8, i64 12, !9, i64 16, !9, i64 24, !10, i64 32}
!8 = !{!"int", !4, i64 0}
!9 = !{!"any pointer", !4, i64 0}
!10 = !{!"_ZTS28mxc_kernel_dispatch_packet_s", !11, i64 0, !11, i64 2, !11, i64 4, !11, i64 6, !11, i64 8, !11, i64 10, !8, i64 12, !8, i64 16, !8, i64 20, !8, i64 24, !8, i64 28, !3, i64 32, !9, i64 40, !3, i64 48, !12, i64 56}
!11 = !{!"short", !4, i64 0}
!12 = !{!"_ZTS12mxc_signal_s", !3, i64 0}
!13 = !{i32 1, i32 -2147483648}
!14 = !{}
!15 = !{i32 0, i32 2147483647}
!16 = !{!8, !8, i64 0}
!17 = distinct !{!17, !18}
!18 = !{!"llvm.loop.mustprogress"}
!19 = !{!7, !8, i64 4}
!20 = !{!7, !9, i64 24}
!21 = !{!7, !8, i64 0}
!22 = !{!23, !9, i64 24}
!23 = !{!"_ZTS28_DynamicParallSchedulerParam", !3, i64 0, !9, i64 8, !9, i64 16, !9, i64 24, !3, i64 32, !3, i64 40, !3, i64 48, !3, i64 56, !3, i64 64, !3, i64 72, !3, i64 80, !3, i64 88, !3, i64 96, !8, i64 104, !8, i64 108, !8, i64 112, !8, i64 116, !8, i64 120, !8, i64 124}
!24 = !{!23, !3, i64 80}
!25 = !{i16 1, i16 1025}
!26 = !{i32 0, i32 1024}
!27 = !{!4, !4, i64 0}
!28 = distinct !{!28, !18}
!29 = distinct !{!29, !18}
!30 = distinct !{!30, !18}
!31 = !{i32 4}
!32 = distinct !{!32, !18}
!33 = distinct !{!33, !34}
!34 = !{!"llvm.loop.unroll.disable"}
!35 = distinct !{!35, !18}
!36 = distinct !{!36, !18}
!37 = distinct !{!37, !18}
!38 = distinct !{!38, !18}
!39 = distinct !{!39, !18}
!40 = distinct !{!40, !18}
!41 = distinct !{!41, !18}
!42 = distinct !{!42, !18}
!43 = distinct !{!43, !34}
!44 = distinct !{!44, !18}
!45 = distinct !{!45, !18}
!46 = distinct !{!46, !18}
!47 = distinct !{!47, !18}
!48 = distinct !{!48, !18}
!49 = distinct !{!49, !18}
